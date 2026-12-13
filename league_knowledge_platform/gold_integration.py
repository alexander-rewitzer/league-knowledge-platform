"""Prepare additive Gold blocks without staging or publishing."""

from .bronze import DEFAULT_BRONZE_CONFIG
from .gold_blocks import PreparedGoldBlocks, prepare_blocks, validate_add_reuse
from .gold_document_models import GoldConfig
from .gold_integration_input import load_integration_source
from .gold_integration_models import IntegrationConfig, require


def validate_prepared_integration(result):
    require(type(result) is PreparedGoldBlocks, "PREPARED_GOLD_BLOCKS")
    validate_add_reuse(result.base_snapshot, result.candidate_snapshot, result.source_reference,
                       result.affected_knowledge_ids, require)
    return result


def prepare_gold_integration(video_id, *, agent=None, gold_config=GoldConfig(), bronze_config=DEFAULT_BRONZE_CONFIG,
                             integration_config=IntegrationConfig(), **source_configs):
    """Prepare additive blocks against one pinned source and Gold snapshot."""
    return prepare_blocks(video_id, load_integration_source, agent=agent, gold_config=gold_config, bronze_config=bronze_config,
                          integration_config=integration_config, **source_configs)
