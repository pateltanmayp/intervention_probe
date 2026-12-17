"""RanchInGreyBinTask: one object into one container; sibling of CannedFoodInBinTask's scene and bin; a bottle like SauceBottlesCrateTask's."""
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
    success = DoneTerm(func=object_in_container, params={"object": "ranch_dressing", "container": "grey_bin", "require_gripper_detached": True})


@dataclass
class RanchInGreyBinTask(Task):
    contact_object_list = [
        "grey_bin", "mug", "mustard", "bowl", "ranch_dressing",
        "bbq_sauce_bottle", "oatmeal_raisin_cookies", "canned_tuna",
        "soft_scrub", "wood_block", "coffee_pot", "bbq_sauce_bottle_01", "table"
    ]
    scene = import_scene("bin_condiments.usda", contact_object_list)
    terminations = Terminations
    instruction = {
        "default": "Put the ranch dressing in the grey bin",
        "specific": "Pick up the ranch dressing bottle and place it in the grey bin",
    }
    episode_length_s: int = 40
    subtasks = [pick_and_place(object=["ranch_dressing"], container="grey_bin", logical="all", score=1.0)]
