import json

from rocketland.config import TIERS
from rocketland.parser import parse_action
from train.sft import pd_demos


def test_demos_land_through_the_text_interface_and_parse():
    demos, info = pd_demos(TIERS["short"], [1, 2, 3], confidence=0.8)
    assert info["outcomes"] == {"success": 3}
    assert info["turns"] == len(demos) > 0
    for d in demos:
        assert d.messages[-1]["role"] == "user"
        p = parse_action(d.reply, mode="tilt")
        assert p.format_ok and p.confidence == 0.8
        assert set(json.loads(d.reply)) == {"predict", "throttle", "tilt_deg"}
