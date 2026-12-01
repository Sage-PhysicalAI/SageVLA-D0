from copy import deepcopy

from vla_inference.validation.inventory import inventory_errors


def observed_operator():
    tensor = {"shape": [50, 128], "dtype": "bfloat16", "device": "cuda:0", "layout": "contiguous"}
    return {"id": "ae.norm.fixture1", "component": "ae", "source": "unit-model.py:10",
            "semantics": "row RMSNorm", "cache": {"role": "none"}, "repeats": 10,
            "inputs": {"x": tensor}, "outputs": {"y": deepcopy(tensor)}}


def test_shapes_and_all_operator_reviews_are_required():
    operator = observed_operator()
    inventory = {"operators": [operator]}
    assert not inventory_errors(inventory)
    assert inventory_errors(inventory, "c")
    operator["reviews"] = {"c": {"experience_search": {"patterns": ["rmsnorm"], "matched": []},
                                 "decision": "deferred", "reason": "unit-profile: no measurable cost"}}
    assert not inventory_errors(inventory, "c")
    operator["inputs"]["x"]["shape"] = ["M", 128]
    assert any("observed shape" in error for error in inventory_errors(inventory))


def test_ae_and_vlm_remain_separate_call_sites():
    ae = observed_operator()
    vlm = deepcopy(ae)
    vlm.update(id="vlm.norm.fixture1", component="vlm")
    vlm["inputs"]["x"]["shape"] = [768, 128]
    assert not inventory_errors({"operators": [ae, vlm]})
    vlm["id"] = ae["id"]
    assert any("duplicate" in error for error in inventory_errors({"operators": [ae, vlm]}))
