#!/usr/bin/env python3
"""Rerun a FAIRyMAGs use case from its data/use-cases/<use case>/workflow.yaml.

The workflow.yaml (schema_version 4) needs no Galaxy ids:

* `input_history`: the history with the input data, found in your Galaxy account
  by its tag; each input in it is found by a tag equal to its name. Import it
  once from `input_history.link` (Galaxy: "Import this history").
* `workflows`: IWC workflows by name and version. They are looked up in the IWC
  manifest and fetched from Dockstore (the iwc-workflows release); a version
  that is not on Dockstore yet is taken from IWC main if that is the same
  release. `sha256` is the file that ran and is checked.
* `steps`, in order: the workflow, its inputs (an input of the input history,
  or an output of an earlier step, optionally without some collection elements:
  `exclude`) and the parameters given at invocation (all others are defaults).
  A step with `operation: exclude_elements` runs no workflow; it copies a
  collection without the listed elements.

The runner imports each workflow once into your account (tagged with its
checksum, so later runs reuse it) and invokes the steps in order, each into a
new history tagged with execution.history_tag, use-case-<use case> and the step name
(bin/download_datasets.py finds the tables by these tags), waiting for one step to finish
before starting the next. Failed jobs are reported but do not stop the run,
unless a later step needs an output that does not exist. With the job cache on
(execution.use_cached_job), restarting after an interruption reuses the jobs
that already finished.

  --dry-run   find the workflows and the inputs, check them, print the plan

Put GALAXY_API=<key> into .env at the repository root (GALAXY_API_KEY in the
environment also works).
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import yaml
from bioblend.galaxy import GalaxyInstance

SCHEMA_VERSION = 4
IWC_MANIFEST = "https://iwc.galaxyproject.org/workflow_manifest.json"
DOCKSTORE_DESCRIPTOR = "https://dockstore.org/api/ga4gh/trs/v2/tools/{trs}/versions/v{version}/GALAXY/descriptor"
IWC_MAIN = "https://raw.githubusercontent.com/galaxyproject/iwc/main/{path}"
TERMINAL_JOB_STATES = {"ok", "error", "deleted", "skipped", "failed", "deleting", "deleted_new"}
FAILED_JOB_STATES = {"error", "failed"}


# --------------------------------------------------------------------------- manifest


def load_manifest(path):
    with open(path) as handle:
        doc = yaml.safe_load(handle)
    validate_manifest(doc)
    return doc


def validate_manifest(doc):
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"workflow.yaml must use schema_version: {SCHEMA_VERSION}")
    if not (doc.get("execution") or {}).get("history_tag"):
        raise ValueError("execution.history_tag: the tag for the histories of this run")
    source = doc.get("input_history") or {}
    if not source.get("tag") or not source.get("inputs"):
        raise ValueError("input_history needs 'tag' and 'inputs'")
    inputs = source["inputs"]
    for name, spec in inputs.items():
        if (spec or {}).get("type") not in {"dataset", "collection"}:
            raise ValueError(f"input {name}: needs 'type' (dataset or collection)")
    workflows = doc.get("workflows") or {}
    for key, spec in workflows.items():
        if not spec.get("name") or not spec.get("version"):
            raise ValueError(f"workflow {key}: needs 'name' and 'version'")
    for key, entries in (doc.get("tables") or {}).items():
        if key not in workflows:
            raise ValueError(f"tables: unknown workflow {key!r}")
        for entry in entries:
            if not entry.get("file") or not entry.get("tag"):
                raise ValueError(f"tables of {key}: every entry needs 'file' and 'tag'")
    seen = set()
    for step in doc.get("steps") or []:
        name = step.get("name")
        if not name or name in seen:
            raise ValueError(f"step names must be present and unique: {name!r}")
        if step.get("operation") == "exclude_elements":
            if not step.get("exclude") or not step.get("output"):
                raise ValueError(f"step {name}: exclude_elements needs 'exclude' and 'output'")
        elif step.get("operation"):
            raise ValueError(f"step {name}: unknown operation {step['operation']!r}")
        elif step.get("workflow") not in workflows:
            raise ValueError(f"step {name}: unknown workflow {step.get('workflow')!r}")
        for label, ref in step_refs(step).items():
            if "input" in ref:
                if ref["input"] not in inputs:
                    raise ValueError(f"step {name}, {label}: unknown input {ref['input']!r}")
            elif ref.get("step") not in seen:
                raise ValueError(f"step {name}, {label}: {ref.get('step')!r} is not an earlier step")
            elif not ref.get("output"):
                raise ValueError(f"step {name}, {label}: step reference needs 'output'")
        seen.add(name)


def step_refs(step):
    if step.get("operation") == "exclude_elements":
        return {"input": step["input"]}
    return step.get("inputs") or {}


# --------------------------------------------------------------------------- workflows


def get_url(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def iwc_entry(manifest, name):
    """The IWC manifest entry of the workflow called `name`."""
    entries = [w for category in manifest for w in category.get("workflows", [])
               if (w.get("definition") or {}).get("name") == name]
    if len(entries) != 1:
        raise RuntimeError(f"IWC has {len(entries)} workflows named {name!r}")
    return entries[0]


def fetch_workflow(spec, manifest, get=get_url):
    """Find an IWC workflow by name and version; return (workflow dict, where it came from)."""
    entry = iwc_entry(manifest, spec["name"])
    version = str(spec["version"])
    url = DOCKSTORE_DESCRIPTOR.format(trs=urllib.parse.quote(entry["trsID"], safe=""), version=version)
    try:
        raw = json.loads(get(url))["content"].encode()
        origin = f"Dockstore {entry['trsID']} v{version}"
    except urllib.error.HTTPError as exc:
        if exc.code != 404 or str(entry["definition"].get("release")) != version:
            raise RuntimeError(f"{spec['name']} v{version} is not on Dockstore and not the current IWC release") from exc
        path = entry["repoPath"].removeprefix("./") + entry["primaryDescriptorPath"]
        raw = get(IWC_MAIN.format(path=path))
        origin = f"IWC main {path} (v{version} not on Dockstore yet)"
    ga = json.loads(raw)
    if str(ga.get("release")) != version:
        raise RuntimeError(f"{spec['name']}: got release {ga.get('release')}, expected {version}")
    digest = hashlib.sha256(raw).hexdigest()
    if spec.get("sha256") and digest != spec["sha256"]:
        raise RuntimeError(f"{spec['name']} v{version}: sha256 {digest} does not match {spec['sha256']}")
    return ga, origin


def checksum_tag(ga):
    raw = json.dumps(ga, sort_keys=True).encode()
    return f"sha256-{hashlib.sha256(raw).hexdigest()[:16]}"


def import_workflow(gi, ga, dry_run=False):
    """Return the id of the workflow in the user's account; import it once (not in a dry run)."""
    tag = checksum_tag(ga)
    for workflow in gi.workflows.get_workflows():
        if tag in (workflow.get("tags") or []) and not workflow.get("deleted"):
            return workflow["id"]
    if dry_run:
        return None
    ga = dict(ga, tags=sorted(set(ga.get("tags") or []) | {tag}))
    return gi.workflows.import_workflow_dict(ga)["id"]


def workflow_labels(ga):
    """Labels of the workflow's inputs (datasets, collections and parameters)."""
    kinds = {"data_input", "data_collection_input", "parameter_input"}
    return {s.get("label") for s in ga["steps"].values() if s.get("type") in kinds and s.get("label")}


# --------------------------------------------------------------------------- inputs


def find_input_history(gi, tag):
    histories = gi.make_get_request(f"{gi.url}/histories", params={"keys": "id,name,tags,deleted,purged"}).json()
    found = [h for h in histories if tag in (h.get("tags") or []) and not h.get("deleted") and not h.get("purged")]
    if len(found) != 1:
        names = ", ".join(f"{h['name']} ({h['id']})" for h in found)
        raise RuntimeError(f"{len(found)} histories tagged {tag}{': ' + names if names else ''}; "
                           "import the input history once (input_history.link) and keep one copy")
    return found[0]


def find_inputs(gi, history_id, specs):
    """Map each input name to {'id', 'src'}: the item tagged with that name in the input history."""
    contents = gi.histories.show_history(history_id, contents=True, deleted=False, visible=True)
    found = {}
    for name, spec in specs.items():
        hits = [c for c in contents if name in (c.get("tags") or [])]
        if len(hits) != 1:
            raise RuntimeError(f"input {name}: {len(hits)} items tagged {name} in the input history")
        kind = hits[0]["history_content_type"]
        if (kind == "dataset_collection") != (spec["type"] == "collection"):
            raise RuntimeError(f"input {name}: expected a {spec['type']}, found a {kind}")
        found[name] = {"id": hits[0]["id"], "src": "hdca" if kind == "dataset_collection" else "hda"}
    return found


# --------------------------------------------------------------------------- collections


def element_identifiers(collection, exclude=()):
    """Element identifiers for a new collection with the same datasets, minus `exclude`."""
    out = []
    for element in collection["elements"]:
        if element["element_identifier"] in exclude:
            continue
        obj = element["object"]
        if element.get("element_type") == "dataset_collection":
            out.append({
                "name": element["element_identifier"],
                "src": "new_collection",
                "collection_type": obj["collection_type"],
                "element_identifiers": element_identifiers(obj),
            })
        else:
            out.append({"name": element["element_identifier"], "src": "hda", "id": obj["id"]})
    return out


def filtered_collection(gi, history_id, hdca_id, exclude, name):
    collection = gi.dataset_collections.show_dataset_collection(hdca_id)
    present = {e["element_identifier"] for e in collection["elements"]}
    missing = set(exclude) - present
    if missing:
        raise RuntimeError(f"elements to exclude not found in collection {hdca_id}: {sorted(missing)}")
    new = gi.histories.create_dataset_collection(history_id, {
        "name": name,
        "collection_type": collection["collection_type"],
        "element_identifiers": element_identifiers(collection, set(exclude)),
        "copy_elements": False,  # same datasets, so the Galaxy job cache still matches
    })
    print(f"  built {name!r}: {len(present) - len(exclude)} of {len(present)} elements", flush=True)
    return {"id": new["id"], "src": "hdca"}


# --------------------------------------------------------------------------- running


def invocation_outputs(invocation):
    outputs = {label: {"id": v["id"], "src": "hda"} for label, v in (invocation.get("outputs") or {}).items()}
    outputs.update({label: {"id": v["id"], "src": "hdca"}
                    for label, v in (invocation.get("output_collections") or {}).items()})
    return outputs


def wait_for_invocation(gi, invocation_id, interval):
    """Wait until the invocation is scheduled and all of its jobs have ended."""
    while True:
        invocation = gi.invocations.show_invocation(invocation_id)
        state = invocation["state"]
        if state in {"failed", "cancelled"}:
            raise RuntimeError(f"invocation {invocation_id} {state}: {invocation.get('messages')}")
        summary = gi.invocations.get_invocation_step_jobs_summary(invocation_id)
        states = {}
        for step in summary:
            for job_state, count in (step.get("states") or {}).items():
                states[job_state] = states.get(job_state, 0) + count
        running = sum(n for s, n in states.items() if s not in TERMINAL_JOB_STATES)
        print(f"  invocation {invocation_id}: {state}, jobs {states}", flush=True)
        if state == "scheduled" and not running:
            failed = sum(n for s, n in states.items() if s in FAILED_JOB_STATES)
            if failed:
                print(f"  warning: {failed} failed job(s); later steps continue with what exists", flush=True)
            return gi.invocations.show_invocation(invocation_id)
        time.sleep(interval)


def resolve_ref(ref, inputs, outputs):
    if "input" in ref:
        return inputs[ref["input"]]
    produced = outputs.get(ref["step"]) or {}
    if ref["output"] not in produced:
        raise RuntimeError(f"step {ref['step']} has no output {ref['output']!r}")
    return produced[ref["output"]]


def history_name(doc, step):
    if step.get("operation"):
        what = step["name"].replace("_", " ")
    else:
        spec = doc["workflows"][step["workflow"]]
        what = f"{spec['name']} v{spec['version']}"
    return f"{doc['title']} | {step.get('setup', '')} | {what}"


def run_tags(doc, step):
    """Tags of a new history; bin/download_datasets.py finds the step's history by them."""
    return [doc["execution"]["history_tag"], f"use-case-{doc['use_case']}", step["name"]]


def run_step(gi, doc, step, inputs, outputs, workflow_ids, interval):
    history = gi.histories.create_history(name=history_name(doc, step))
    hid = history["id"]
    gi.histories.update_history(hid, tags=run_tags(doc, step))
    print(f"  history {hid}: {history['name']}", flush=True)
    if step.get("operation") == "exclude_elements":
        source = resolve_ref(step["input"], inputs, outputs)
        new = filtered_collection(gi, hid, source["id"], step["exclude"], step["output"])
        return {"history": hid, "invocation": None, "outputs": {step["output"]: new}}

    values = {}
    for label, ref in (step.get("inputs") or {}).items():
        value = resolve_ref(ref, inputs, outputs)
        if ref.get("exclude"):
            name = f"{ref.get('output', ref.get('input'))} without {len(ref['exclude'])} element(s)"
            value = filtered_collection(gi, hid, value["id"], ref["exclude"], name)
        values[label] = value
    values.update(step.get("parameters") or {})
    invocation = gi.workflows.invoke_workflow(
        workflow_ids[step["workflow"]], inputs=values, history_id=hid, inputs_by="name",
        use_cached_job=bool(doc.get("execution", {}).get("use_cached_job")),
    )
    print(f"  invocation {invocation['id']}", flush=True)
    done = wait_for_invocation(gi, invocation["id"], interval)
    return {"history": hid, "invocation": invocation["id"], "outputs": invocation_outputs(done)}


def check_labels(doc, workflows):
    """Inputs and parameters of each step must be inputs of its workflow."""
    problems = []
    for step in doc["steps"]:
        if step.get("operation"):
            continue
        labels = workflow_labels(workflows[step["workflow"]])
        given = set(step.get("inputs") or {}) | set(step.get("parameters") or {})
        if given - labels:
            problems.append(f"{step['name']}: not workflow inputs: {sorted(given - labels)}")
    return problems


def print_plan(doc, origins):
    print(f"{doc['title']} on {doc['galaxy_url']}: {len(doc['steps'])} step(s)")
    for key, origin in origins.items():
        spec = doc["workflows"][key]
        print(f"  workflow {key}: {spec['name']} v{spec['version']} from {origin}")
    for step in doc["steps"]:
        what = step.get("workflow") or step.get("operation")
        excluded = [e for ref in step_refs(step).values() for e in ref.get("exclude", [])] + step.get("exclude", [])
        extra = f"  (without {', '.join(excluded)})" if excluded else ""
        print(f"  {step['name']:<36} {what}{extra}")
    print(flush=True)


def run(config, api_key, dry_run=False, interval=None):
    doc = load_manifest(config)
    manifest = json.loads(get_url(IWC_MANIFEST))
    used = sorted({s["workflow"] for s in doc["steps"] if s.get("workflow")})
    fetched = {key: fetch_workflow(doc["workflows"][key], manifest) for key in used}
    workflows = {key: ga for key, (ga, _) in fetched.items()}
    print_plan(doc, {key: origin for key, (_, origin) in fetched.items()})

    gi = GalaxyInstance(url=doc["galaxy_url"], key=api_key)
    source = find_input_history(gi, doc["input_history"]["tag"])
    inputs = find_inputs(gi, source["id"], doc["input_history"]["inputs"])
    print(f"input history: {source['name']} ({source['id']}); inputs: {', '.join(inputs)}")
    problems = check_labels(doc, workflows)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    if problems:
        raise RuntimeError(f"{len(problems)} problem(s); nothing was run")
    workflow_ids = {key: import_workflow(gi, ga, dry_run) for key, ga in workflows.items()}
    if dry_run:
        print("--dry-run: workflows and inputs found and checked, nothing run.")
        return {}

    interval = interval or doc.get("execution", {}).get("poll_interval_seconds", 60)
    outputs, results = {}, {}
    for step in doc["steps"]:
        print(f"\nSTEP {step['name']}", flush=True)
        result = run_step(gi, doc, step, inputs, outputs, workflow_ids, interval)
        outputs[step["name"]] = result["outputs"]
        results[step["name"]] = result
    print("\nNew histories (history / invocation per step):")
    print(yaml.safe_dump({name: {"history": r["history"], "invocation": r["invocation"]}
                          for name, r in results.items()}, sort_keys=False))
    return results


def api_key_from_env():
    key = os.environ.get("GALAXY_API_KEY") or os.environ.get("GALAXY_API")
    if key:
        return key
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(env_path):
        with open(env_path) as handle:
            for line in handle:
                name, separator, value = line.strip().partition("=")
                if separator and name in {"GALAXY_API_KEY", "GALAXY_API"}:
                    return value.strip().strip("'\"")
    raise RuntimeError("set GALAXY_API_KEY (or GALAXY_API) or add it to .env")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="data/use-cases/<use case>/workflow.yaml")
    parser.add_argument("--dry-run", action="store_true", help="find and check everything, run nothing")
    parser.add_argument("--poll-interval", type=int, help="seconds between status checks")
    args = parser.parse_args()
    try:
        run(args.config, api_key_from_env(), args.dry_run, args.poll_interval)
    except (KeyError, RuntimeError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
