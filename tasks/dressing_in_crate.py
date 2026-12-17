"""DressingInCrateTask: one object into one container; sibling of SauceBottlesCrateTask's scene and crate, the other bottle."""
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_in_container, pick_and_place
from robolab.core.task.task import Task


@configclass
class Terminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=object_in_container, params={"object": "salad_dressing_bottle", "container": "purple_crate", "require_gripper_detached": True})


@dataclass
class DressingInCrateTask(Task):
    contact_object_list = [
        "bbq_sauce_bottle", "purple_crate", "table", "ceramic_mug", "salad_dressing_bottle"
    ]
    scene = import_scene("bottles_crate.usda", contact_object_list)
    terminations = Terminations
    instruction = {
        "default": "Put the salad dressing bottle in the crate",
        "specific": "Pick up the white bottle lying on its side and place it inside the purple crate",
    }
    episode_length_s: int = 40
    subtasks = [pick_and_place(object=["salad_dressing_bottle"], container="purple_crate", logical="all", score=1.0)]
