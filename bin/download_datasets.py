#!/usr/bin/env python3
"""Download the tables of a FAIRyMAGs use case from its Galaxy histories.

Reads data/use-cases/<use case>/workflow.yaml. For every step whose workflow has
entries under `tables`, it finds the step's history in your Galaxy account by
its tags (use-case-<use case>, the step name, and --tag), picks each table by
its Galaxy tag, and saves it as data/use-cases/<use case>/<setup>/<file>, with
a <file>.provenance.json naming the history and dataset it came from.

Usage:
    python3 bin/download_datasets.py data/use-cases/aeromicrobiome/workflow.yaml

  --tag TAG      the histories to read: by default execution.history_tag of
                 workflow.yaml (the histories bin/run_workflows.py made), or
                 fairymags-publication (the published histories; works in the
                 account that owns them)
  --out DIR      write below DIR instead of the use-case folder
  --dry-run      report which dataset each table would be saved from
  --overwrite    download tables that already exist again
  --allow-error  write collections with failed elements, without those elements

Put GALAXY_API=<key> into .env at the repository root (GALAXY_API_KEY in the
environment also works).
"""

import argparse
import hashlib
import json
import os
import sys
import time

import yaml
from bioblend.galaxy import GalaxyInstance

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(REPO_ROOT, "data")



def api_key():
    key = os.environ.get("GALAXY_API_KEY") or os.environ.get("GALAXY_API")
    if key:
        return key
    env_path = os.path.join(REPO_ROOT, ".env")
    if os.path.exists(env_path):
        with open(env_path) as fh:
            for line in fh:
                name, separator, value = line.strip().partition("=")
                if separator and name in {"GALAXY_API_KEY", "GALAXY_API"}:
                    return value.strip().strip("'\"")
    sys.exit("set GALAXY_API_KEY (or GALAXY_API) or add it to .env")


def get_datasets(gi, hid, max_retries=5, backoff=5.0):
    items, offset = [], 0
    while True:
        try:
            batch = gi.datasets.get_datasets(history_id=hid, limit=500, offset=offset)
        except Exception as exc:
            print(f"    error at offset {offset}: {exc}", flush=True)
            for a in range(max_retries):
                time.sleep(backoff * (a + 1))
                try:
                    batch = gi.datasets.get_datasets(history_id=hid, limit=500, offset=offset)
                    break
                except Exception as e:
                    print(f"    retry {a+1}/{max_retries}: {e}", flush=True)
            else:
                raise
        if not batch:
            break
        items.extend(batch)
        offset += len(batch)
        if len(batch) < 500:
            break
    return items


def entry_label(entry):
    """Describe an entry's selector, for log and error messages."""
    if entry.get("tag"):
        label = f"tag {entry['tag']!r}"
    elif entry.get("id"):
        label = f"id {entry['id']!r}"
    else:
        label = "entry without tag or id"
    if entry.get("name"):
        label += f" named like {entry['name']!r}"
    return label


def select_matches(items, entry):
    """Return the datasets an entry refers to, in preference order.

    An entry is selected either by `tag` or, when the producing workflow does
    not tag the output, by the exact `id` of the dataset or collection. `id`
    takes precedence when both are present.

    Optional keys on an entry:
      concat:  when true, prefer a collection over individual datasets. Tags
               such as `bakta_annotation_tabular` are also applied to every
               per-MAG file, so without this the first non-empty individual
               file would be saved instead of the combined table.
      name:    case-insensitive substring that must appear in the dataset
               name, used to pick among several datasets sharing one tag.
      pick:    "last" keeps only the match with the highest hid, for outputs
               that differ only by position (CheckM2 runs on the pooled bins
               and, later, on the dereplicated MAGs with the same name).
    """
    if entry.get("id"):
        matches = [d for d in items if d.get("id") == entry["id"]]
    elif entry.get("tag"):
        tag = entry["tag"].lower()
        matches = [
            d for d in items
            if any(t.replace("name:", "").lower() == tag for t in (d.get("tags") or []))
        ]
    else:
        matches = []
    name_filter = entry.get("name")
    if name_filter:
        wanted = name_filter.lower()
        matches = [d for d in matches if wanted in (d.get("name") or "").lower()]
    if entry.get("concat", False):
        collections = [d for d in matches if d.get("type") == "collection"]
        if collections:
            matches = collections
    if entry.get("pick") == "last" and matches:
        if any(d.get("hid") is None for d in matches):
            raise ValueError(f"pick: last needs hids for {entry_label(entry)}")
        matches = [max(matches, key=lambda d: d["hid"])]
    elif entry.get("pick") not in (None, "last"):
        raise ValueError(f"Unknown pick value {entry['pick']!r}")
    return matches


def download(gi, did, retries=3):
    for a in range(retries):
        try:
            return gi.datasets.download_dataset(did, use_default_filename=False)
        except Exception:
            if a == retries - 1:
                raise
            time.sleep(5 * (a + 1))


PENDING_STATES = {"new", "upload", "queued", "running", "setting_metadata", "deferred", "paused"}
FAILED_STATES = {"error", "failed_metadata", "discarded"}
ALLOW_ERROR_HINT = "; set allow_error: true to download it anyway"


class SkipEntry(Exception):
    """A candidate cannot be used. The caller prints the reason and moves on."""

    def __init__(self, message):
        super().__init__(message)
        self.reason = message


def state_of(obj):
    return (obj.get("state") or "").lower()


def collection_elements(gi, hid, did):
    info = gi.histories.show_dataset_collection(hid, did)
    return [(e["element_identifier"], e["object"]) for e in info["elements"]]


def usable_elements(elements, allow_error, label):
    """Return the elements that may be written, refusing unfinished collections.

    Raises SkipEntry when the collection is still being produced, or when it
    has failed elements and the entry does not set allow_error: true. Failed
    elements are dropped from the result, so the table is written without them.
    """
    pending = [n for n, o in elements if state_of(o) in PENDING_STATES]
    if pending:
        raise SkipEntry(
            f"{label} not finished: {len(pending)}/{len(elements)} element(s) still pending"
        )
    failed = [n for n, o in elements if state_of(o) in FAILED_STATES]
    if failed and not allow_error:
        raise SkipEntry(
            f"{label}: {len(failed)}/{len(elements)} element(s) failed"
            f"{ALLOW_ERROR_HINT}"
        )
    return [e for e in elements if state_of(e[1]) not in FAILED_STATES], failed


def download_combined(gi, d, hid, concat, allow_error=False):
    """Download a dataset, or if it is a collection, concat its element files."""
    if d["type"] != "collection":
        state = state_of(d)
        if state in PENDING_STATES:
            raise SkipEntry(f"dataset still {state}")
        if state in FAILED_STATES and not allow_error:
            raise SkipEntry(f"dataset is {state}{ALLOW_ERROR_HINT}")
        return download(gi, d["id"]), d["name"]

    elements = collection_elements(gi, hid, d["id"])
    usable, failed = usable_elements(elements, allow_error, "collection")
    if failed:
        print(f"    omitting {len(failed)}/{len(elements)} failed element(s)", flush=True)
    parts = [download(gi, o["id"]) for _, o in usable]
    if not concat:
        content = "\n".join(p.decode() for p in parts).encode()
        return content, d["name"]

    bodies = []
    names = []
    for (el_name, _), content in zip(usable, parts):
        text = content.decode()
        lines = text.splitlines(keepends=True)
        if bodies and lines and bodies[0].splitlines()[0] == lines[0].rstrip("\n"):
            lines = lines[1:]
        bodies.append("".join(lines))
        names.append(el_name)
    return "".join(bodies).encode(), " + ".join(names)


def preview_state(gi, d, hid, allow_error):
    """Report how usable a candidate is, without downloading it."""
    if d.get("type") != "collection":
        state = state_of(d)
        if state in PENDING_STATES:
            raise SkipEntry(f"dataset still {state}")
        if state in FAILED_STATES and not allow_error:
            raise SkipEntry(f"dataset is {state}{ALLOW_ERROR_HINT}")
        return " (errored, allow_error set)" if state in FAILED_STATES else ""
    elements = collection_elements(gi, hid, d["id"])
    usable, failed = usable_elements(elements, allow_error, "collection")
    note = f" ({len(usable)}/{len(elements)} elements usable"
    if failed:
        note += f", {len(failed)} failed omitted"
    return note + ")"


DRY_RUN = False


def find_step_history(histories, use_case, step, tag):
    """The newest history carrying the use-case, step and run tags."""
    wanted = {f"use-case-{use_case}", step, tag}
    found = [h for h in histories if wanted <= set(h.get("tags") or [])
             and not h.get("deleted") and not h.get("purged")]
    found.sort(key=lambda h: h.get("update_time") or "", reverse=True)
    if len(found) > 1:
        print(f"  note: {len(found)} histories tagged {sorted(wanted)}; using the newest")
    return found[0] if found else None


def save_table(gi, history, items, entry, target, allow_error):
    """Download one table; return a message."""
    matches = select_matches(items, entry)
    if not matches:
        return f"WARNING: no dataset with {entry_label(entry)} -> {entry['file']} skipped"
    if DRY_RUN:
        d = matches[0]
        note = preview_state(gi, d, history["id"], allow_error)
        more = f" (+{len(matches) - 1} more candidates)" if len(matches) > 1 else ""
        return f"would write {entry['file']} from {d.get('type')} hid={d.get('hid')} {d.get('name')!r}{note}{more}"
    for d in matches:
        content, source = download_combined(gi, d, history["id"], entry.get("concat", False), allow_error)
        if content:
            break
    else:
        return f"WARNING: only empty datasets with {entry_label(entry)} -> {entry['file']} skipped"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "wb") as fh:
        fh.write(content)
    record = {"history_id": history["id"], "history_name": history["name"], "selected_id": d["id"],
              "tag": entry.get("tag"), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    with open(target + ".provenance.json", "w") as fh:
        fh.write(json.dumps(record, indent=2) + "\n")
    return f"{entry['file']} <- {source} ({len(content)} B)"


def main():
    global DRY_RUN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="data/use-cases/<use case>/workflow.yaml")
    parser.add_argument("--tag", help="default: execution.history_tag of workflow.yaml")
    parser.add_argument("--out")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-error", action="store_true")
    args = parser.parse_args()
    DRY_RUN = args.dry_run

    with open(args.config) as fh:
        doc = yaml.safe_load(fh)
    tag = args.tag or doc["execution"]["history_tag"]
    out = args.out or os.path.dirname(os.path.abspath(args.config))
    gi = GalaxyInstance(url=doc["galaxy_url"], key=api_key())
    histories = gi.make_get_request(f"{gi.url}/histories", params={
        "keys": "id,name,tags,update_time,deleted,purged"}).json()

    for step in doc["steps"]:
        entries = (doc.get("tables") or {}).get(step.get("workflow")) or []
        if not entries:
            continue
        history = find_step_history(histories, doc["use_case"], step["name"], tag)
        if history is None:
            print(f"{step['name']}: no history tagged use-case-{doc['use_case']}, {step['name']}, {tag}\n")
            continue
        print(f"{step['name']}: {history['name']}")
        items = None
        for entry in entries:
            target = os.path.join(out, step["setup"], entry["file"])
            if os.path.exists(target) and not args.overwrite and not DRY_RUN:
                print(f"  SKIP {step['setup']}/{entry['file']}: exists (use --overwrite)")
                continue
            if items is None:
                items = get_datasets(gi, history["id"])
            try:
                print("  " + save_table(gi, history, items, entry, target, args.allow_error), flush=True)
            except SkipEntry as skip:
                print(f"  SKIP {entry['file']}: {skip.reason}")
        print()


if __name__ == "__main__":
    main()
