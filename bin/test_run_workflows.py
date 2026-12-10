"""Offline checks for bin/run_workflows.py and the use-case workflow.yaml files."""

import glob
import hashlib
import io
import json
import os
import re
import unittest
import urllib.error
from unittest.mock import Mock

from run_workflows import (
    element_identifiers,
    fetch_workflow,
    find_inputs,
    invocation_outputs,
    load_manifest,
    resolve_ref,
    validate_manifest,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def manifest(steps):
    return {
        "schema_version": 4, "use_case": "t", "title": "T", "galaxy_url": "https://example.org",
        "execution": {"history_tag": "my-run"},
        "input_history": {"tag": "fairymags-input-t", "inputs": {"reads": {"type": "collection"}}},
        "workflows": {"w": {"name": "W", "version": "1.0"}},
        "steps": steps,
    }


def step(name, inputs):
    return {"name": name, "workflow": "w", "inputs": inputs, "parameters": {}}


QC = step("qc", {"Raw reads": {"input": "reads"}})
MAGS = step("mags", {"Reads": {"step": "qc", "output": "trimmed"}})


class ManifestTests(unittest.TestCase):
    def test_valid(self):
        validate_manifest(manifest([QC, MAGS]))

    def test_later_step_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "not an earlier step"):
            validate_manifest(manifest([MAGS, QC]))

    def test_unknown_input_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown input"):
            validate_manifest(manifest([step("qc", {"Raw reads": {"input": "nope"}})]))

    def test_exclude_operation_needs_output(self):
        op = {"name": "x", "operation": "exclude_elements", "input": {"input": "reads"}, "exclude": ["a"]}
        with self.assertRaisesRegex(ValueError, "needs 'exclude' and 'output'"):
            validate_manifest(manifest([op]))

    def test_workflow_needs_name_and_version(self):
        doc = manifest([QC])
        del doc["workflows"]["w"]["version"]
        with self.assertRaisesRegex(ValueError, "'name' and 'version'"):
            validate_manifest(doc)

    def test_tables_need_known_workflow_file_and_tag(self):
        doc = manifest([QC])
        doc["tables"] = {"other": [{"file": "a.tsv", "tag": "t"}]}
        with self.assertRaisesRegex(ValueError, "unknown workflow"):
            validate_manifest(doc)
        doc["tables"] = {"w": [{"file": "a.tsv"}]}
        with self.assertRaisesRegex(ValueError, "'file' and 'tag'"):
            validate_manifest(doc)

    def test_use_case_manifests_are_valid_and_free_of_galaxy_ids(self):
        paths = glob.glob(os.path.join(ROOT, "data/use-cases/*/workflow.yaml"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            load_manifest(path)
            with open(path) as handle:
                self.assertIsNone(re.search(r"\b[0-9a-f]{16}\b", handle.read()), path)


IWC = [{"workflows": [{
    "definition": {"name": "W", "release": "1.0"},
    "trsID": "#workflow/github.com/iwc-workflows/w/main",
    "repoPath": "./workflows/w", "primaryDescriptorPath": "/w.ga",
}]}]


def ga(release):
    return json.dumps({"name": "W", "release": release, "steps": {}}).encode()


def not_found(url):
    raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO())


class FetchTests(unittest.TestCase):
    def test_dockstore_release(self):
        raw = ga("0.9")
        get = Mock(return_value=json.dumps({"content": raw.decode()}).encode())
        workflow, origin = fetch_workflow({"name": "W", "version": "0.9"}, IWC, get)
        self.assertEqual(workflow["release"], "0.9")
        self.assertIn("v0.9/GALAXY/descriptor", get.call_args.args[0])
        self.assertIn("Dockstore", origin)

    def test_current_release_from_iwc_main_when_not_on_dockstore(self):
        def get(url):
            if "dockstore" in url:
                not_found(url)
            self.assertTrue(url.endswith("/main/workflows/w/w.ga"))
            return ga("1.0")
        workflow, origin = fetch_workflow({"name": "W", "version": "1.0"}, IWC, get)
        self.assertIn("IWC main", origin)

    def test_unknown_old_version_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "not on Dockstore"):
            fetch_workflow({"name": "W", "version": "0.1"}, IWC, not_found)

    def test_checksum_checked(self):
        raw = ga("0.9")
        get = Mock(return_value=json.dumps({"content": raw.decode()}).encode())
        fetch_workflow({"name": "W", "version": "0.9", "sha256": hashlib.sha256(raw).hexdigest()}, IWC, get)
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            fetch_workflow({"name": "W", "version": "0.9", "sha256": "0" * 64}, IWC, get)

    def test_unknown_name_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "0 workflows named"):
            fetch_workflow({"name": "X", "version": "1.0"}, IWC, Mock())


class InputTests(unittest.TestCase):
    def gi(self, contents):
        gi = Mock()
        gi.histories.show_history.return_value = contents
        return gi

    def test_found_by_name_tag(self):
        gi = self.gi([{"id": "c1", "tags": ["raw_reads"], "history_content_type": "dataset_collection"},
                      {"id": "d1", "tags": ["grouping"], "history_content_type": "dataset"}])
        found = find_inputs(gi, "h", {"raw_reads": {"type": "collection"}, "grouping": {"type": "dataset"}})
        self.assertEqual(found, {"raw_reads": {"id": "c1", "src": "hdca"}, "grouping": {"id": "d1", "src": "hda"}})

    def test_missing_duplicate_or_wrong_type_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "0 items tagged"):
            find_inputs(self.gi([]), "h", {"raw_reads": {"type": "collection"}})
        two = [{"id": i, "tags": ["raw_reads"], "history_content_type": "dataset_collection"} for i in "ab"]
        with self.assertRaisesRegex(RuntimeError, "2 items tagged"):
            find_inputs(self.gi(two), "h", {"raw_reads": {"type": "collection"}})
        with self.assertRaisesRegex(RuntimeError, "expected a collection"):
            find_inputs(self.gi([{"id": "d", "tags": ["raw_reads"], "history_content_type": "dataset"}]),
                        "h", {"raw_reads": {"type": "collection"}})


class ResolutionTests(unittest.TestCase):
    def test_input_and_step_refs(self):
        inputs = {"reads": {"id": "in1", "src": "hdca"}}
        self.assertEqual(resolve_ref({"input": "reads"}, inputs, {}), {"id": "in1", "src": "hdca"})
        outputs = {"qc": {"trimmed": {"id": "t1", "src": "hdca"}}}
        self.assertEqual(resolve_ref({"step": "qc", "output": "trimmed"}, inputs, outputs)["id"], "t1")
        with self.assertRaisesRegex(RuntimeError, "no output"):
            resolve_ref({"step": "qc", "output": "other"}, inputs, outputs)

    def test_invocation_outputs(self):
        inv = {"outputs": {"report": {"id": "d1"}}, "output_collections": {"bins": {"id": "c1"}}}
        self.assertEqual(invocation_outputs(inv), {"report": {"id": "d1", "src": "hda"},
                                                   "bins": {"id": "c1", "src": "hdca"}})

    def test_element_identifiers_exclude_and_nesting(self):
        collection = {"elements": [
            {"element_identifier": "s1", "element_type": "dataset_collection",
             "object": {"collection_type": "paired", "elements": [
                 {"element_identifier": "forward", "element_type": "hda", "object": {"id": "f1"}},
                 {"element_identifier": "reverse", "element_type": "hda", "object": {"id": "r1"}}]}},
            {"element_identifier": "s2", "element_type": "dataset_collection",
             "object": {"collection_type": "paired", "elements": []}},
        ]}
        ids = element_identifiers(collection, {"s2"})
        self.assertEqual(len(ids), 1)
        self.assertEqual(ids[0]["src"], "new_collection")
        self.assertEqual([e["id"] for e in ids[0]["element_identifiers"]], ["f1", "r1"])


if __name__ == "__main__":
    unittest.main()
