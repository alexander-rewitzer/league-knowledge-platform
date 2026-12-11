"""Disposition accounting shared by preparation and durable history validation."""

from collections import Counter
from dataclasses import dataclass, field

from .gold_models import GoldStatus, _text


CATEGORIES = frozenset({"INSUFFICIENT_CONTEXT", "UNCERTAINTY", "LOW_UTILITY", "OTHER"})
STATUSES = ("INTEGRATED", "ALREADY_REPRESENTED", "REDUNDANT", "OMITTED")


@dataclass(frozen=True, slots=True)
class GoldItemDisposition:
    source_item_id: str
    status: str
    references: tuple[str, ...] = ()
    reason_category: str | None = None
    reason: str | None = field(default=None, repr=False)


def validate_dispositions(dispositions, item_ids, check):
    check(type(dispositions) is tuple, "DISPOSITION_SHAPE")
    by_id = {}
    for row in dispositions:
        check(type(row) is GoldItemDisposition and type(row.source_item_id) is str
              and type(row.status) is str and row.status in STATUSES, "DISPOSITION_SHAPE")
        check(row.source_item_id in item_ids and row.source_item_id not in by_id, "DISPOSITION_ITEMS")
        by_id[row.source_item_id] = row
        refs = row.references
        check(type(refs) is tuple and all(type(ref) is str and bool(ref) for ref in refs)
              and len(set(refs)) == len(refs), "DISPOSITION_REFERENCE")
        if row.status == "OMITTED":
            check(not refs and type(row.reason_category) is str and row.reason_category in CATEGORIES,
                  "OMISSION_CATEGORY")
            _text(row.reason)
        elif row.status == "ALREADY_REPRESENTED":
            check(bool(refs) and row.reason_category is None, "REPRESENTED_REFERENCE")
            _text(row.reason)
        else:
            check(row.reason is None and row.reason_category is None, "DISPOSITION_SHAPE")
            check(bool(refs) == (row.status == "REDUNDANT"), "DISPOSITION_REFERENCE")
    check(set(by_id) == set(item_ids), "DISPOSITION_COVERAGE")

    # Resolve chains without recursion. Each removed node is known to have
    # genuine represented terminals once all of its dependencies are resolved.
    pending = {}
    parents = {}
    ready = []
    for item, row in by_id.items():
        if row.status in ("INTEGRATED", "ALREADY_REPRESENTED"):
            ready.append(item)
        elif row.status == "REDUNDANT":
            pending[item] = len(row.references)
            for ref in row.references:
                check(ref in by_id and by_id[ref].status != "OMITTED", "REDUNDANCY_REFERENCE")
                parents.setdefault(ref, []).append(item)
    for item in ready:
        for parent in parents.get(item, ()):
            pending[parent] -= 1
            if pending[parent] == 0:
                del pending[parent]
                ready.append(parent)
    check(not pending, "REDUNDANCY_CYCLE")
    return by_id


@dataclass(frozen=True, slots=True)
class GoldCoverageReceipt:
    dispositions: tuple[GoldItemDisposition, ...]
    total: int
    integrated: int
    already_represented: int
    redundant: int
    omitted: int
    omission_counts: tuple[tuple[str, int], ...]
    represented_ratio: tuple[int, int] | None
    omission_ratio: tuple[int, int] | None
    integrated_links: tuple[tuple[str, str, str], ...] = ()

    @property
    def represented_coverage(self):
        return self.represented_ratio[0] / self.represented_ratio[1] if self.represented_ratio else None

    @property
    def omission_share(self):
        return self.omission_ratio[0] / self.omission_ratio[1] if self.omission_ratio else None


def coverage_receipt(dispositions, integrated_links=()):
    rows = tuple(sorted(dispositions, key=lambda row: row.source_item_id))
    counts = Counter(row.status for row in rows)
    reasons = Counter(row.reason_category for row in rows if row.status == "OMITTED")
    total, omitted = len(rows), counts["OMITTED"]
    return GoldCoverageReceipt(rows, total, *(counts[status] for status in STATUSES),
                               tuple(sorted(reasons.items())), (total - omitted, total) if total else None,
                               (omitted, total) if total else None, integrated_links)


def coverage_links(dispositions, source_reference, effects, operations):
    integrated = {row.source_item_id for row in dispositions if row.status == "INTEGRATED"}
    content_support = {
        change.knowledge_id: {ref.source_item_id for ref in change.after.provenance
                              if ref.source_knowledge_artifact == source_reference}
        for change in effects.units if change.after.status is GoldStatus.ACTIVE
        and (change.before is None or change.before.content != change.after.content)
    }
    links = set()
    for operation in operations:
        kind = operation.kind.value
        if kind in {"NO_CHANGE", "LINK"}:
            continue
        if kind == "FLAG_CONFLICT":
            targets = {placement.knowledge_id for placement in operation.new_placements}
        elif kind == "MERGE":
            targets = {operation.survivor_id}
        else:
            targets = set(operation.affected_knowledge_ids)
        for target in targets & content_support.keys():
            additional = {addition.provenance.source_item_id for addition in operation.support
                          if addition.knowledge_id == target
                          and addition.provenance.source_knowledge_artifact == source_reference}
            newly_created = kind in {"CREATE", "FLAG_CONFLICT"}
            attributed = additional if newly_created else (
                set(operation.source_item_ids) | additional | set(operation.reused_source_item_ids))
            for item in integrated & attributed & content_support[target]:
                links.add((item, operation.operation_id, target))
    return tuple(sorted(links))


def validate_coverage_effects(receipt, item_ids, source_reference, before, effects, operations, check):
    check(type(receipt) is GoldCoverageReceipt, "COVERAGE_RECEIPT")
    rows = validate_dispositions(receipt.dispositions, item_ids, check)
    links = coverage_links(receipt.dispositions, source_reference, effects, operations)
    expected = coverage_receipt(receipt.dispositions, links)
    check(all(type(count) is int for count in (receipt.total, receipt.integrated,
              receipt.already_represented, receipt.redundant, receipt.omitted))
          and all(type(count) is int for _, count in receipt.omission_counts)
          and all(ratio is None or (type(ratio) is tuple and len(ratio) == 2
                  and all(type(n) is int for n in ratio))
                  for ratio in (receipt.represented_ratio, receipt.omission_ratio))
          and receipt == expected, "COVERAGE_COUNTS")
    omitted = {item for item, row in rows.items() if row.status == "OMITTED"}
    contributors = {item for operation in operations for item in operation.source_item_ids}
    support = {a.provenance.source_item_id for a in effects.provenance_additions
               if a.provenance.source_knowledge_artifact == source_reference}
    after_changes = {change.knowledge_id: change.after for change in effects.units}
    for operation in operations:
        if not operation.reused_source_item_ids:
            continue
        target = operation.survivor_id or operation.affected_knowledge_ids[0]
        check(target in before, "REUSED_SUPPORT_TARGET")
        original, final = before[target], after_changes.get(target, before[target])
        exact = {ref.source_item_id for ref in set(original.provenance).intersection(final.provenance)
                 if ref.source_knowledge_artifact == source_reference}
        selected = set(operation.reused_source_item_ids)
        check(selected <= exact & rows.keys() and not selected.intersection(operation.source_item_ids),
              "REUSED_SUPPORT_REFERENCE")
        support.update(selected)
    check(not omitted.intersection(contributors | support), "OMITTED_SUPPORT")
    integrated_support = {item for item, _, _ in links}
    for row in rows.values():
        if row.status == "INTEGRATED":
            check(row.source_item_id in integrated_support, "INTEGRATED_EFFECT")
        elif row.status == "ALREADY_REPRESENTED":
            check(all(ref in before and before[ref].status is GoldStatus.ACTIVE for ref in row.references),
                  "REPRESENTED_REFERENCE")
    check(not rows or len(omitted) < len(rows), "NO_REPRESENTED_SOURCE_ITEMS")
