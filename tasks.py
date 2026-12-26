# type: ignore
import pathlib
import time

import torch
from birder.common import cli
from invoke import Exit
from invoke import task
from jinja2 import StrictUndefined
from jinja2 import Template

from birder_clip.common import fs_ops
from birder_clip.common import lib
from birder_clip.model_registry import registry
from birder_clip.net.base import CaptionGeneratorMixin
from birder_clip.net.base import ZeroShotMixin

if pathlib.Path(__file__).parent != pathlib.Path().resolve():
    print("Can only run from the root directory, aborting...")
    raise SystemExit

COLOR_GRAY = 37
COLOR_GREEN = 32
COLOR_RED = 91
DEFAULT_COLOR = COLOR_GRAY

PROJECT_DIR = "birder_clip"
HF_DOCS_DIR = "docs/internal/hf_model_cards"
HF_MODEL_CARD_TEMPLATE = "docs/internal/model_card_template.md.j2"


def echo(msg: str, color: int = DEFAULT_COLOR) -> None:
    print(f"\033[1;{color}m{msg}\033[0m")


#####################
# Linting and testing
#####################


@task
def ci(ctx, coverage=False, failfast=False):
    """
    Run all linters and tests, set return code 0 only if everything succeeded.
    """

    tic = time.time()

    return_code = 0

    if pylint(ctx) != 0:
        return_code = 1
        if failfast is True:
            echo("CI Failed", color=COLOR_RED)
            raise Exit(code=return_code)

    if sec(ctx) != 0:
        return_code = 1
        if failfast is True:
            echo("CI Failed", color=COLOR_RED)
            raise Exit(code=return_code)

    if pytest(ctx, coverage, failfast) != 0:
        return_code = 1
        if failfast is True:
            echo("CI Failed", color=COLOR_RED)
            raise Exit(code=return_code)

    echo("")
    toc = time.time()
    echo(f"CI took {(toc - tic):.1f}s")
    if return_code == 0:
        echo("CI Passed", color=COLOR_GREEN)

    else:
        echo("CI Failed", color=COLOR_RED)

    raise Exit(code=return_code)


@task
def pylint(ctx):
    """
    Run pylint & flake8 on all Python files, type check and formatting check
    """

    return_code = 0

    # pylint
    result = ctx.run(
        f"python -m pylint *.py tests {PROJECT_DIR}",
        echo=True,
        pty=True,
        warn=True,
    )
    if result.exited != 0:
        return_code = 1
        echo("Failed", color=COLOR_RED)
    else:
        echo("Passed", color=COLOR_GREEN)

    # flake8
    result = ctx.run("python -m flake8 .", echo=True, pty=True, warn=True)
    if result.exited != 0:
        return_code = 1
        echo("Failed", color=COLOR_RED)
    else:
        echo("Passed", color=COLOR_GREEN)

    # mypy type checking
    result = ctx.run(
        "python -m mypy --pretty --show-error-codes .",
        echo=True,
        pty=True,
        warn=True,
    )
    if result.exited != 0:
        return_code = 1
        echo("Failed", color=COLOR_RED)
    else:
        echo("Passed", color=COLOR_GREEN)

    # Format check, black
    result = ctx.run("python -m black --check .", echo=True, pty=True, warn=True)
    if result.exited != 0:
        return_code = 1
        echo("Failed", color=COLOR_RED)
    else:
        echo("Passed", color=COLOR_GREEN)

    # Import check, isort
    result = ctx.run("python -m isort --check-only .", echo=True, pty=True, warn=True)
    if result.exited != 0:
        return_code = 1
        echo("Failed", color=COLOR_RED)
    else:
        echo("Passed", color=COLOR_GREEN)

    return return_code


@task
def sec(ctx):
    """
    Run security related analysis
    """

    return_code = 0

    result = ctx.run("python -m bandit -r .", echo=True, pty=True, warn=True)

    if result.exited != 0:
        return_code = 1
        echo("Failed", color=COLOR_RED)

    else:
        echo("Passed", color=COLOR_GREEN)

    return return_code


@task
def pytest(ctx, coverage=False, failfast=False):
    """
    Run Python tests
    """

    return_code = 0

    if coverage is True:
        result = ctx.run(
            f"python -m coverage run --source={PROJECT_DIR} -m unittest discover -s tests -v",
            echo=True,
            pty=True,
            warn=True,
        )
        ctx.run("python -m coverage report", echo=True, pty=True, warn=True)
    else:
        failfast_str = " --failfast" if failfast is True else ""
        result = ctx.run(f"python -m unittest discover -s tests -v{failfast_str}", echo=True, pty=True, warn=True)

    if result.exited != 0:
        return_code = 1
        echo("Failed", color=COLOR_RED)
    else:
        echo("Passed", color=COLOR_GREEN)

    return return_code


#################
# Model registry
#################


@task
def model_pre_publish(
    _ctx,
    model,
    tag=None,
    image_encoder=None,
    text_encoder=None,
    text_decoder=None,
    embed_dim=None,
    tokenizer=None,
    epoch=None,
    hf=True,
):
    """
    Generate data required for publishing a model
    """

    if embed_dim is not None:
        embed_dim = int(embed_dim)

    network_name = lib.get_image_text_network_name(
        model,
        tag=tag,
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        text_decoder=text_decoder,
        embed_dim=embed_dim,
        tokenizer=tokenizer,
    )
    net, model_info = fs_ops.load_model(
        torch.device("cpu"),
        model,
        tag=tag,
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        text_decoder=text_decoder,
        embed_dim=embed_dim,
        tokenizer=tokenizer,
        epoch=epoch,
        inference=True,
    )

    num_params = sum(p.numel() for p in net.parameters())
    num_params = round(num_params / 1_000_000, 1)
    size = lib.get_size_from_signature(model_info.signature)
    context_length = lib.get_context_length_from_signature(model_info.signature)

    # Check if model already in manifest
    if registry.pretrained_exists(network_name) is True:
        echo("NOTICE: Model already in manifest")
    else:
        echo("Model not in manifest, generating ModelMetadata information")

    path = fs_ops.model_path(network_name, epoch=epoch)
    file_size = pathlib.Path(path).stat().st_size
    file_size = round(file_size / 1024 / 1024, 1)
    sha256 = cli.calc_sha256(path)

    print(f'"resolution": {size}')
    print(f'"context_length": {context_length}')
    print(f'"file_size": {file_size}')
    print(f'"params": {num_params}')
    print(f'"sha256": "{sha256}"')

    # Generate HF model card
    if hf is True:
        model_card_path = pathlib.Path(HF_DOCS_DIR).joinpath(f"{network_name}.md")
        if model_card_path.exists() is False:
            echo("Model card does not exist, creating from template")
            with open(HF_MODEL_CARD_TEMPLATE, mode="r", encoding="utf-8") as handle:
                template_str = handle.read()

            template = Template(template_str, undefined=StrictUndefined, keep_trailing_newline=True)
            model_card = template.render(
                model_name=network_name,
                num_params=num_params,
                size=size,
                context_length=context_length,
                embedding_size=net.embedding_size,
                zero_shot=isinstance(net, ZeroShotMixin),
                caption=isinstance(net, CaptionGeneratorMixin),
            )

            echo(f"Writing model card at {model_card_path}...")
            with open(model_card_path, mode="w", encoding="utf-8") as handle:
                handle.write(model_card)
