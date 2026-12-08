"""
Helper util for handling anthropic-specific cost calculation
- e.g.: prompt caching
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Optional

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, Required, TypedDict

import litellm
from litellm.cost.shared.pricing_bridge import price_model
from litellm.cost.shared.utils import (
    generic_cost_per_token,
    get_provider_specific_geo_multiplier,
    get_provider_specific_speed_multiplier,
    get_web_search_requests_from_usage,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.types.llms.anthropic import ADVISOR_MESSAGE_ITERATION

if TYPE_CHECKING:
    from litellm.types.utils import ModelInfo, Usage


# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#how-refusals-are-billed
_REFUSAL_CATEGORIES_BILLED_BEFORE_OUTPUT: Final = frozenset({"bio", "frontier_llm", "reasoning_extraction"})


ANTHROPIC_API_HOST: Final = "api.anthropic.com"


class _RefusalStopDetails(TypedDict, total=False):
    category: ReadOnly[object]


_REFUSAL_STOP_DETAILS: Final[TypeAdapter[_RefusalStopDetails]] = TypeAdapter(_RefusalStopDetails)


class _AdvisorIteration(TypedDict, total=False):
    type: ReadOnly[Required[str]]
    model: ReadOnly[Required[str]]


_USAGE_ITERATIONS: Final[TypeAdapter[Sequence[object] | None]] = TypeAdapter(Sequence[object] | None)
_ADVISOR_ITERATION: Final[TypeAdapter[_AdvisorIteration]] = TypeAdapter(_AdvisorIteration)


def is_unbilled_refusal(message: Mapping[str, object], output_tokens: int) -> bool:
    """Whether Anthropic bills nothing for ``message``: a refusal before any output, outside the categories it bills.

    ``message`` carries the Messages API ``stop_reason`` and ``stop_details``, and ``output_tokens`` is what its usage
    reports. A refusal after partial output is billed, so any output token keeps the charge."""
    if message.get("stop_reason") != "refusal" or output_tokens > 0:
        return False
    try:
        category: Final = _REFUSAL_STOP_DETAILS.validate_python(message.get("stop_details")).get("category")
    except ValidationError:
        return True
    return not (isinstance(category, str) and category in _REFUSAL_CATEGORIES_BILLED_BEFORE_OUTPUT)


def cost_per_token(
    model: str, usage: "Usage", service_tier: str | None = None, model_info: "ModelInfo | None" = None
) -> tuple[float, float]:
    """
    Prompt and completion cost of ``usage`` on an Anthropic model, with the speed and geo uplifts its row carries.

    ``model`` is the model name without provider prefix, ``service_tier`` the tier the response was served at and
    ``model_info`` the deployment's effective prices when they override the public rates.
    """
    priced: Final = price_model(
        model=model, provider="anthropic", usage=usage, service_tier=service_tier, row=model_info
    )
    executor_prompt, executor_completion = (
        priced if priced is not None else _python_cost_per_token(model, usage, service_tier, model_info)
    )
    advisor_prompt, advisor_completion = advisor_iterations_cost(usage)
    return executor_prompt + advisor_prompt, executor_completion + advisor_completion


def _advisor_iterations(usage: "Usage") -> tuple[Mapping[str, object], ...]:
    try:
        iterations: Final = _USAGE_ITERATIONS.validate_python(attribute_or_none(usage, "iterations")) or ()
    except ValidationError:
        return ()
    mappings: Final = (as_str_mapping(iteration) for iteration in iterations)
    return tuple(it for it in mappings if it is not None and it.get("type") == ADVISOR_MESSAGE_ITERATION)


def has_advisor_iterations(usage: "Usage") -> bool:
    return bool(_advisor_iterations(usage))


def advisor_iterations_cost(usage: "Usage") -> tuple[float, float]:
    """Prompt and completion cost of the ``advisor_message`` iterations in ``usage``, each at the public rates of the
    advisor model it names. Anthropic bills them apart from the executor and leaves them out of its top-level usage.
    Pricing commitments are per model, so the executor's tier and deployment overrides do not carry over."""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    costs: Final = tuple(
        generic_cost_per_token(
            model=_ADVISOR_ITERATION.validate_python(iteration)["model"],
            usage=AnthropicConfig().calculate_usage(usage_object=iteration, reasoning_content=None),
            custom_llm_provider="anthropic",
        )
        for iteration in _advisor_iterations(usage)
    )
    return sum(prompt for prompt, _ in costs), sum(completion for _, completion in costs)


def _python_cost_per_token(
    model: str, usage: "Usage", service_tier: str | None, model_info: "ModelInfo | None"
) -> tuple[float, float]:
    """Main's pricing, for a call the Rust core leaves to Python."""
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="anthropic",
        service_tier=service_tier,
        model_info=model_info,
    )
    try:
        effective_info: Final = (
            model_info
            if model_info is not None
            else litellm.get_model_info(model=model, custom_llm_provider="anthropic")
        )
        geo: Final = get_provider_specific_geo_multiplier(model_info=effective_info, usage=usage)
        speed: Final = get_provider_specific_speed_multiplier(model_info=effective_info, usage=usage)
    except Exception:  # noqa: BLE001  # copied from main: an unreadable uplift prices the call without either uplift
        return prompt_cost, completion_cost
    return prompt_cost * speed * geo, completion_cost * speed * geo


def get_cost_for_anthropic_web_search(
    model_info: Optional["ModelInfo"] = None,
    usage: Optional["Usage"] = None,
) -> float:
    """
    Get the cost of using a web search tool for Anthropic.
    """
    from litellm.types.utils import SearchContextCostPerQuery

    ## Check if web search requests are in the usage object
    if model_info is None:
        return 0.0

    if usage is None:
        return 0.0
    web_search_requests: Final = get_web_search_requests_from_usage(usage)
    if web_search_requests is None:
        return 0.0

    ## Get the cost per web search request
    search_context_pricing: Final[SearchContextCostPerQuery] = (
        model_info.get("search_context_cost_per_query") or SearchContextCostPerQuery()
    )
    cost_per_web_search_request: Final = search_context_pricing.get("search_context_size_medium", 0.0)
    if cost_per_web_search_request is None or cost_per_web_search_request == 0.0:
        return 0.0

    ## Calculate the total cost
    total_cost: Final = cost_per_web_search_request * web_search_requests
    return total_cost
