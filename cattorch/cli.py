"""The ``cattorch`` command line.

``cattorch export MODEL`` exports a model and checks it against PyTorch;
``cattorch generate`` exports a text generator (a recurrent one for a Hugging
Face Mamba, Mamba-2 or RWKV model), with its tokenizer and a demo project when
it can; ``cattorch add PROJECT SPRITE...`` adds exported sprites to a project. ``MODEL`` is ``module:name`` or ``path/to/file.py:name``
(a module, a class to construct without arguments, or a function returning a
module), or a ``.pt`` file saved with ``torch.save(model)``.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import pickle
import re
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from cattorch import __version__
from cattorch.errors import CattorchError, warn
from cattorch.util.paths import output_file
from cattorch.scratch.archive import dumps
from cattorch.util.validation import is_int


# Exit statuses, documented in docs/projects-and-cli.md.
EXIT_OK = 0
EXIT_EXPORT_FAILED = 1
EXIT_USAGE = 2
EXIT_VERIFY_FAILED = 3


class CommandError(Exception):
    """A problem with the command's arguments, reported without a traceback."""


def load_model(spec: str) -> tuple[nn.Module, str]:
    """Load ``MODEL`` and return it with a default output name."""
    if ":" in spec and not Path(spec).exists():
        location, _, attribute = spec.rpartition(":")
        if location.endswith(".py"):
            path = Path(location)
            if not path.exists():
                raise CommandError(f"no such file: {location}")
            module_spec = importlib.util.spec_from_file_location(path.stem, path)
            assert module_spec is not None and module_spec.loader is not None
            module = importlib.util.module_from_spec(module_spec)
            sys.path.insert(0, str(path.resolve().parent))
            sys.modules[path.stem] = module
            module_spec.loader.exec_module(module)
        else:
            sys.path.insert(0, str(Path.cwd()))
            try:
                module = importlib.import_module(location)
            except ModuleNotFoundError as error:
                # Only the named module; a missing import inside it is the
                # module's own problem, best shown with its traceback.
                if error.name is None or not (
                    location == error.name or location.startswith(f"{error.name}.")
                ):
                    raise
                raise CommandError(
                    f"no module named {error.name!r}; run cattorch from the directory that "
                    "contains it, put it on PYTHONPATH, or use file.py:name"
                ) from None
        try:
            value = getattr(module, attribute)
        except AttributeError:
            raise CommandError(f"{location} has no attribute {attribute!r}") from None
        if callable(value) and not isinstance(value, nn.Module):
            value = value()
        name = attribute
    else:
        path = Path(spec)
        if not path.exists():
            raise CommandError(f"no such file: {spec}; use module:name or file.py:name")
        if not path.is_file():
            raise CommandError(f"{spec} is not a file")
        value = _load_pickled_module(path)
        name = path.stem
    if not isinstance(value, nn.Module):
        raise CommandError(f"{spec} is a {type(value).__name__}, not an nn.Module")
    return value.eval(), name.lower()


def _load_pickled_module(path: Path):
    """Unpickle a ``torch.save(model)`` file, explaining a missing class."""
    # Pickle stores the model's class by module and name, so the module must
    # be importable. Look beside the file and in the working directory too,
    # as ``python`` run there would; appended, so they shadow nothing.
    for directory in (str(Path.cwd()), str(path.resolve().parent)):
        if directory not in sys.path:
            sys.path.append(directory)
    try:
        # A whole pickled module can only be loaded by unpickling it.
        return torch.load(path, weights_only=False, map_location="cpu")
    except (ModuleNotFoundError, AttributeError) as error:
        if isinstance(error, AttributeError) and "Can't get attribute" not in str(error):
            raise
        defined_in_main = "__main__" in str(error)
        raise CommandError(
            f"can't load {path}: {error}. torch.save(model) stores the model's class by "
            "module and name, so that class must be importable when the file is loaded: "
            "run cattorch where its module is, or put the module on PYTHONPATH. "
            + (
                "This class was defined in the script that saved the model; move it to a "
                "module and save the model again, or "
                if defined_in_main else "Or "
            )
            + "export it with file.py:name, naming a function that builds the model"
        ) from None
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise CommandError(
            f"can't load {path} as a model saved with torch.save(model): {error}"
        ) from None


def _shape(text: str) -> tuple[int, ...]:
    message = f"{text!r} is not a shape such as 1,28,28"
    try:
        shape = tuple(int(part) for part in re.split(r"[,x]", text))
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if any(extent < 1 for extent in shape):
        raise argparse.ArgumentTypeError(message)
    return shape


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive whole number")
    return value


def _dynamic(text: str) -> tuple[int, int, int, int]:
    match = re.fullmatch(r"(\d+)(?:\.(\d+))?=(\d+):(\d+)", text)
    if match is None:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not INPUT[.DIM]=MIN:MAX, such as 0=1:32 or 0.1=1:64"
        )
    index, dim, low, high = match.groups()
    return int(index), int(dim or 0), int(low), int(high)


def _example_inputs(args, model):
    if _given(args, "vocab") and not args.tokens:
        raise CommandError("--vocab needs --tokens")
    inputs = [torch.randn(shape) for shape in args.shape]
    inputs += [torch.randint(0, args.vocab, shape) for shape in args.tokens]
    if inputs:
        return tuple(inputs)
    from cattorch.models.markers import has_entrypoints, marked_example_inputs

    if has_entrypoints(model) or marked_example_inputs(model) is not None:
        return None
    raise CommandError(
        "give the model's inputs with --shape (floats) or --tokens (token IDs), "
        "or mark it with @cattorch.example_inputs"
    )


def _calibration(path: str | None):
    """``--calibration FILE``: a ``torch.save``'d list of calibration items."""
    if path is None:
        return None
    try:
        items = torch.load(path, weights_only=True, map_location="cpu")
    except (OSError, pickle.UnpicklingError, RuntimeError, EOFError) as error:
        raise CommandError(f"can't load --calibration {path}: {error}") from None
    if isinstance(items, torch.Tensor) or not isinstance(items, (list, tuple)):
        raise CommandError(
            f"--calibration {path} must hold a list saved with torch.save, such as a list "
            "of input tensors (export) or of [1, length] token tensors (generate)"
        )
    return list(items)


def _quantization(args):
    """The ``QuantizationConfig`` the quantization flags ask for, or ``None``.

    The flags mirror ``QuantizationConfig``'s fields; per-weight settings
    belong here too.
    """
    from cattorch import QuantizationConfig

    if args.quantize is None:
        for flag, value in (("--quantize-method", args.quantize_method),
                            ("--calibration", args.calibration)):
            if value is not None:
                raise CommandError(f"{flag} needs --quantize")
        return None
    method = args.quantize_method or "symmetric"
    if method == "gptq" and args.calibration is None:
        raise CommandError("--quantize-method gptq needs --calibration")
    if method != "gptq" and args.calibration is not None:
        raise CommandError("--calibration is only used by --quantize-method gptq")
    return QuantizationConfig(bits=args.quantize, method=method)


def _export_options(args) -> dict:
    """The ``transpile`` options the common flags ask for."""
    from cattorch import StorageConfig

    options: dict = {
        "optimization": args.optimization,
        "storage": StorageConfig(precision=args.precision),
        "quantization": _quantization(args),
        "calibration": _calibration(args.calibration),
        "sig_figs": args.sig_figs,
    }
    if args.name is not None:
        options["name"] = args.name
    return options


def _max_abs_error(check) -> float:
    """The largest error of any comparison in a ``verify`` result.

    A program call that ended with another status than expected compared
    nothing, and counts as infinite, as an output of the wrong length does.
    """
    from cattorch.results import (
        MultiOutputVerifyResult, ProgramVerifyResult, VerifyResult,
    )

    if isinstance(check, VerifyResult):
        return check.max_abs_error
    if isinstance(check, MultiOutputVerifyResult):
        comparisons = list(check.outputs)
        mismatched = False
    else:
        assert isinstance(check, ProgramVerifyResult)
        comparisons = [
            comparison for call in check.calls
            for comparison in (*call.outputs, *call.states.values())
        ]
        mismatched = any(call.status != call.expected_status for call in check.calls)
    errors = [comparison.max_abs_error for comparison in comparisons]
    if mismatched:
        errors.append(float("inf"))
    return max(errors, default=0.0)


def _summary(result) -> dict:
    """A result's fields, by their Python names, for the JSON summary.

    ``lists`` adds the global lists a project uses the sprite through, as
    ``broadcasts`` gives the messages that run it.
    """
    fields = [
        "path", "sprite_name", "archive_bytes", "expanded_json_bytes", "block_count",
        "list_count", "sharded_lists", "warnings", "max_context", "vocabulary_size", "top_k",
        "tokenizer_type", "token_count", "fallback_operations", "approximate_operations",
        "broadcasts",
    ]
    report = {}
    for field in fields:
        if hasattr(result, field):
            value = getattr(result, field)
            report[field] = str(value) if isinstance(value, Path) else value
    lists = [spec.list_name for spec in (*getattr(result, "inputs", ()), *getattr(result, "outputs", ()))]
    for entry in getattr(result, "entrypoints", ()):
        lists += [spec.list_name for spec in (*entry.inputs, *entry.outputs)]
    lists += [state.list_name for state in getattr(result, "states", ())]
    if hasattr(result, "tokenizer_type"):
        from cattorch import interface

        lists.append(interface.global_name(result.sprite_name, interface.TOKEN_IDS))
    report["lists"] = list(dict.fromkeys(lists))
    return report


class _Outputs(NamedTuple):
    sprite: Path
    tokenizer: Path
    project: Path


def _outputs(output: str | None, name: str) -> _Outputs:
    """Every file a command writes, from ``-o`` or the model's name.

    ``-o`` may be a bare path or end in ``.sprite3`` or ``.sb3``; other dots
    stay in the name, so ``-o net.v2`` writes ``net.v2.sprite3``.
    """
    if output is None:
        # Named after the model, beside a directory of the same name (such
        # as an --hf directory) rather than in it.
        return _Outputs(
            sprite=Path(f"{name}.sprite3"),
            tokenizer=Path(f"{name}_tokenizer.sprite3"),
            project=Path(f"{name}.sb3"),
        )
    suffix = Path(output).suffix
    base = output[: -len(suffix)] if suffix.lower() in {".sprite3", ".sb3"} else output
    return _Outputs(
        sprite=output_file(base, ".sprite3", parameter="-o"),
        tokenizer=output_file(f"{base}_tokenizer", ".sprite3", parameter="-o"),
        project=output_file(base, ".sb3", parameter="-o"),
    )


def _export(args) -> int:
    from cattorch.transpiler import transpile
    from cattorch.verify import verify
    from cattorch.projects.project import build_project

    if args.labels is not None and not args.project:
        raise CommandError("--labels needs --project")
    options = _export_options(args)
    model, name = load_model(args.model)
    example = _example_inputs(args, model)
    dynamic: dict[int, dict[int, tuple[int, int]]] = {}
    for index, dim, low, high in args.dynamic:
        if dim in dynamic.get(index, {}):
            raise CommandError(f"--dynamic gives input {index}'s dimension {dim} twice")
        dynamic.setdefault(index, {})[dim] = (low, high)
    outputs = _outputs(args.output, name)
    result = transpile(model, example, outputs.sprite, dynamic=dynamic or None, **options)
    report = _summary(result)
    passed = True
    if not args.no_verify:
        # PyTorch runs with the values the sprite stores, so lossy storage
        # is checked tightly; approximate kernels need a looser tolerance.
        quantization = options["quantization"]
        # GPTQ can't be reproduced, so it is checked against the float model.
        gptq = quantization is not None and quantization.method == "gptq"
        stored: dict = {} if gptq else dict(
            quantization=quantization, storage=options["storage"], sig_figs=options["sig_figs"],
        )
        if args.optimization == "fast" or gptq:
            atol, rtol = 0.05, 0.05
        elif quantization is not None or args.precision != "float32" or args.sig_figs:
            # Long sums over stored values accumulate float32 rounding.
            atol, rtol = 1e-3, 1e-4
        else:
            atol, rtol = 1e-4, 1e-5
        check = verify(model, example, result, atol=atol, rtol=rtol, **stored)
        passed = check.passed
        report["verify"] = {"passed": check.passed, "max_abs_error": _max_abs_error(check)}
    if args.project:
        labels = args.labels.split(",") if args.labels else None
        project = build_project(
            result, outputs.project, example_inputs=example or (), labels=labels,
        )
        report["project"] = {"path": str(project.path)}
    print(dumps(report, indent=2))
    return EXIT_OK if passed else EXIT_VERIFY_FAILED


def _from_pretrained(flag: str, name: str, loader: str):
    """Load a Hugging Face model or tokenizer that ``flag`` names.

    A missing transformers, or a name that can't be loaded, is a problem
    with the arguments, as a ``MODEL`` that can't be loaded is.
    """
    try:
        import transformers
    except ImportError:
        raise CommandError(
            f'{flag} needs transformers: pip install "cattorch[tokenizers]"'
        ) from None
    try:
        return getattr(transformers, loader).from_pretrained(name)
    except OSError as error:
        raise CommandError(f"can't load {flag} {name}: {error}") from None


def _generate(args) -> int:
    from cattorch import (
        GenerationProgram, RecurrentGenerationProgram, transpile, transpile_tokenizer,
    )
    from cattorch.models.huggingface_recurrent import recurrent_family
    from cattorch.projects.project import build_project

    if args.model and args.hf:
        raise CommandError("give MODEL or --hf REPO, not both")
    if not args.model and not args.hf:
        raise CommandError("give a MODEL or --hf REPO")
    if not args.project:
        for flag, value in (
            ("--max-new-tokens", "max_new_tokens"), ("--temperature", "temperature"),
            ("--eos-token-id", "eos_token_id"),
        ):
            if _given(args, value):
                raise CommandError(f"{flag} sets the project's demo; it needs --project")
    options = _export_options(args)
    tokenizer = None
    if args.hf:
        model = _from_pretrained("--hf", args.hf, "AutoModelForCausalLM").eval()
        name = args.hf.rstrip("/").split("/")[-1].lower()
        tokenizer = _from_pretrained(
            "--hf" if args.tokenizer is None else "--tokenizer",
            args.tokenizer or args.hf, "AutoTokenizer",
        )
    else:
        model, name = load_model(args.model)
        if args.tokenizer:
            tokenizer = _from_pretrained("--tokenizer", args.tokenizer, "AutoTokenizer")
    if args.project and tokenizer is None:
        raise CommandError("--project needs a tokenizer that exports to Scratch; pass --tokenizer")
    outputs = _outputs(args.output, name)
    program: GenerationProgram | RecurrentGenerationProgram
    if recurrent_family(model) is not None:
        # Without --max-context a recurrent model takes any number of tokens.
        program = RecurrentGenerationProgram(max_context=args.max_context, top_k=args.top_k)
    else:
        program = GenerationProgram(
            64 if args.max_context is None else args.max_context, top_k=args.top_k,
        )
    result = transpile(model, program, outputs.sprite, **options)
    report = _summary(result)
    eos, eos_warnings = _eos_token_id(args, tokenizer, result.vocabulary_size)
    tokenizer_result = None
    tokenizer_error = None
    if tokenizer is not None:
        try:
            tokenizer_result = transpile_tokenizer(tokenizer, outputs.tokenizer, name="tokenizer")
            report["tokenizer"] = _summary(tokenizer_result)
        except (ValueError, TypeError) as error:
            tokenizer_error = str(error)
            report["tokenizer"] = {"error": tokenizer_error}
    if args.project:
        if tokenizer_result is None:
            raise CommandError(
                "--project needs a tokenizer that exports to Scratch; "
                + (tokenizer_error or "pass --tokenizer")
            )
        project = build_project(
            result, outputs.project, tokenizer=tokenizer_result,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            eos_token_id=eos,
        )
        report["project"] = {
            "path": str(project.path), "warnings": [*eos_warnings, *project.warnings],
        }
    print(dumps(report, indent=2))
    return EXIT_OK


def _eos_token_id(args, tokenizer, vocabulary: int) -> tuple[int | None, list[str]]:
    """The token ID that ends the demo's continuations, and any warning.

    ``--eos-token-id`` must be one of the model's token IDs. Without it, the
    tokenizer's end token is used if it is one; a tokenizer with more IDs
    than the model (an added ``</s>``) may give one past them, which the
    demo can never generate, so it is dropped with a warning.
    """
    if not args.project:
        return None, []
    if args.eos_token_id is not None:
        if not 0 <= args.eos_token_id < vocabulary:
            raise CommandError(
                f"--eos-token-id {args.eos_token_id} is not a token ID of the model, whose "
                f"vocabulary has {vocabulary}"
            )
        return args.eos_token_id, []
    eos = getattr(tokenizer, "eos_token_id", None)
    if not is_int(eos):
        return None, []
    if 0 <= eos < vocabulary:
        return eos, []
    message = (
        f"the tokenizer's end token, ID {eos}, is not a token ID of the model, whose "
        f"vocabulary has {vocabulary}, so the demo runs to --max-new-tokens; pass "
        "--eos-token-id to stop at another token"
    )
    warn(message)
    return None, [message]


def _temperature(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number of 0 or more")
    return value


def _token_id(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a token ID, which is 0 or more")
    return value


def _analyze(args) -> int:
    import dataclasses
    import zipfile

    from cattorch.projects.benchmark_analysis import analyze_benchmark

    if not Path(args.project).is_file():
        raise CommandError(f"no such file: {args.project}")
    try:
        analysis = analyze_benchmark(args.project)
    except (zipfile.BadZipFile, KeyError, StopIteration):
        raise CommandError(
            f"{args.project} is not a cattorch benchmark project (.sb3) saved after running"
        ) from None
    print(dumps(dataclasses.asdict(analysis), indent=2))
    return EXIT_OK


def _add(args) -> int:
    import dataclasses

    from cattorch.projects.add_to_project import add_to_project

    project = add_to_project(args.project, args.sprites, args.output, replace=args.replace)
    report = dataclasses.asdict(project)
    report["path"] = str(project.path)
    print(dumps(report, indent=2))
    return EXIT_OK


class _Given(argparse._StoreAction):
    """Stores an option and records that it was given, for options with a default."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        setattr(namespace, f"_given_{self.dest}", True)


def _given(args, dest: str) -> bool:
    """Whether the command line gave the option stored in ``dest``."""
    return getattr(args, f"_given_{dest}", False)


class _HelpFormatter(argparse.HelpFormatter):
    """Shows each option's default, unless its help already says it."""

    def _get_help_string(self, action):
        help_text = action.help or ""
        if (
            action.option_strings and "default" not in help_text
            and action.default not in (None, False, [], argparse.SUPPRESS)
        ):
            help_text += " (default: %(default)s)"
        return help_text


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cattorch", description="Export PyTorch models to Scratch.",
        formatter_class=_HelpFormatter,
        epilog=(
            f"exit status: {EXIT_OK} success, {EXIT_EXPORT_FAILED} the export failed, "
            f"{EXIT_USAGE} invalid arguments, {EXIT_VERIFY_FAILED} the sprite didn't "
            "match PyTorch"
        ),
    )
    parser.add_argument("--version", action="version", version=f"cattorch {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    def options(command):
        command.add_argument(
            "-o", "--output",
            help="output path, with or without .sprite3 or .sb3; the sprite, tokenizer "
            "(NAME_tokenizer.sprite3) and project (NAME.sb3) are named after it "
            "(default: the model's name, lowercased)",
        )
        command.add_argument(
            "--name", help="the sprite's name in Scratch (default: the output file's name)",
        )
        command.add_argument(
            "--optimization", choices=("exact", "fast"), default="exact",
            help="fast uses approximate kernels",
        )
        command.add_argument(
            "--precision", choices=("float32", "float16"), default="float32",
            help="how stored weights are kept: StorageConfig(precision=...)",
        )
        command.add_argument(
            "--quantize", type=int, choices=(4, 6, 8), metavar="BITS",
            help="quantize matrix weights to 4, 6 or 8 bits: QuantizationConfig(bits=...) "
            "(default: no quantization)",
        )
        command.add_argument(
            "--quantize-method", choices=("symmetric", "gptq"),
            help="how --quantize quantizes; gptq needs --calibration (default: symmetric)",
        )
        command.add_argument(
            "--calibration", metavar="FILE",
            help="GPTQ calibration data: a list saved with torch.save, of input tensors "
            "(export) or [1, length] token tensors (generate) (default: none)",
        )
        command.add_argument(
            "--sig-figs", type=_positive, metavar="N",
            help="round stored values to N significant figures (default: no rounding)",
        )
        command.add_argument(
            "--project", action="store_true",
            help="also write a runnable .sb3 project around the sprite",
        )

    export = commands.add_parser(
        "export", help="export a model as a sprite and verify it", formatter_class=_HelpFormatter,
    )
    export.add_argument("model", help="module:name, file.py:name, or a torch.save'd .pt file")
    export.add_argument(
        "--shape", type=_shape, action="append", default=[],
        help="a random float input of this shape, such as 1,28,28; repeat for more inputs "
        "(default: the model's @example_inputs)",
    )
    export.add_argument(
        "--tokens", type=_shape, action="append", default=[],
        help="a token-ID input of this shape, after the --shape inputs (default: none)",
    )
    export.add_argument(
        "--vocab", type=_positive, default=2, action=_Given,
        help="--tokens IDs are random, below this",
    )
    export.add_argument(
        "--dynamic", type=_dynamic, action="append", default=[],
        help="let an input's length vary: INPUT[.DIM]=MIN:MAX, such as 0=1:32, like "
        "transpile(dynamic=...) (default: fixed lengths)",
    )
    export.add_argument(
        "--labels", help="comma-separated output labels for the project (default: none)",
    )
    export.add_argument(
        "--no-verify", action="store_true", help="skip the check against PyTorch",
    )
    options(export)
    export.set_defaults(run=_export)

    generate = commands.add_parser(
        "generate", help="export a text generator", formatter_class=_HelpFormatter,
    )
    generate.add_argument(
        "model", nargs="?",
        help="a forward(tokens) -> logits model, or a Hugging Face Mamba, Mamba-2 or RWKV model",
    )
    generate.add_argument(
        "--hf", metavar="REPO",
        help="a Hugging Face model name or directory, instead of MODEL (default: none)",
    )
    generate.add_argument(
        "--tokenizer",
        help="a Hugging Face tokenizer name or directory (default: --hf's tokenizer)",
    )
    generate.add_argument(
        "--max-context", type=_positive, metavar="N",
        help="the most tokens the generator reads between resets (default: 64; "
        "unlimited for a Mamba, Mamba-2 or RWKV model)",
    )
    generate.add_argument(
        "--top-k", type=_positive, metavar="K",
        help="also list the K largest logits and their token IDs, 1 to 64, in the "
        "sprite's top k lists (default: none)",
    )
    generate.add_argument(
        "--max-new-tokens", type=_positive, default=40, metavar="N", action=_Given,
        help="the most tokens the project's demo adds to a prompt",
    )
    generate.add_argument(
        "--temperature", type=_temperature, default=0.8, action=_Given,
        help="the project's demo's starting sampling temperature; 0 always picks the "
        "likeliest token",
    )
    generate.add_argument(
        "--eos-token-id", type=_token_id, metavar="ID", action=_Given,
        help="the token ID that ends a continuation (default: the tokenizer's end token)",
    )
    options(generate)
    generate.set_defaults(run=_generate)

    add = commands.add_parser(
        "add", help="add exported sprites to a Scratch project, after its own sprites",
        formatter_class=_HelpFormatter,
    )
    add.add_argument("project", help="the .sb3 project to add the sprites to")
    add.add_argument(
        "sprites", nargs="+", metavar="SPRITE", help="a .sprite3 exported by cattorch",
    )
    add.add_argument(
        "-o", "--output", required=True,
        help="the .sb3 to write, with or without .sb3; it may be PROJECT itself",
    )
    add.add_argument(
        "--replace", action="store_true",
        help="replace the project's sprite of the same name instead of refusing",
    )
    add.set_defaults(run=_add)

    analyze = commands.add_parser(
        "analyze-benchmark", help="print a saved benchmark project's results as JSON",
        formatter_class=_HelpFormatter,
    )
    analyze.add_argument(
        "project", help="a benchmark .sb3 saved from Scratch after it ran",
    )
    analyze.set_defaults(run=_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line; return its exit status.

    ``EXIT_USAGE`` (2) is invalid arguments, from argparse or from cattorch's
    own checks of them (``ValueError`` and ``TypeError``, which cattorch
    raises for invalid arguments); ``EXIT_EXPORT_FAILED`` (1) an export that
    failed (a ``CattorchError``, or a file that can't be read or written);
    ``EXIT_VERIFY_FAILED`` (3) a sprite that didn't match PyTorch.
    """
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit:
        return int(exit.code or 0)
    try:
        return args.run(args)
    except CattorchError as error:
        print(f"cattorch: error: {error}", file=sys.stderr)
        return EXIT_EXPORT_FAILED
    except (CommandError, ValueError, TypeError) as error:
        print(f"cattorch: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    # OSError covers an unreadable file, an unwritable output, and a Hugging
    # Face model or tokenizer that can't be found.
    except OSError as error:
        print(f"cattorch: error: {error}", file=sys.stderr)
        return EXIT_EXPORT_FAILED


if __name__ == "__main__":
    sys.exit(main())
