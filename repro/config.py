"""S1 task configuration loading and inspection; no training side effects."""

import copy
import fnmatch
import hashlib
from pathlib import Path

import yaml


METHODS = ("sprede", "awac_r", "qfilter", "td3", "rlpd")


class ConfigError(ValueError):
    pass


class UniqueLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ConfigError("Duplicate YAML key: {}".format(key))
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def load_yaml(path):
    with Path(path).open() as stream:
        return yaml.load(stream, Loader=UniqueLoader)


def leaves(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, prefix + ("." if prefix else "") + str(key))
    else:
        yield prefix, value


# Task -> its fixed Main demonstrations (path under the data root, sha256 of the file bytes).
# FetchPickAndPlace-v2: roadmap/roadmap_ibrl_compare_harder.md C1 (same 25/3/4 dimensions and 50-step horizon).
TASK_DEMOS = {
    "FetchPush-v2": ("Main/FetchPush-v2.pkl", "ee5639bfd22a6530684f11dfc73dfc60539ec98fe7f0773fe81895da89deb15e"),
    "FetchPickAndPlace-v2": ("Main/FetchPickAndPlace-v2.pkl",
                             "8bc4bc600770eb6243ade5dfebb1e41e43dff4ad3000ecd7ec1e31c3e6334535"),
    "FetchSlide-v2": ("Main/FetchSlide-v2.pkl",
                      "7a9ff80ccb36f0b8e6998e5f984976d3c5f2a479348b2935fcb97f40f475812a"),
}
# Evaluation reset bank per task (repro.checks eval-bank; same reset rule, zero-action probe, no training).
TASK_EVAL_BANKS = {
    "FetchPush-v2": "repro/eval-bank.json",
    "FetchPickAndPlace-v2": "repro/eval-bank-pickandplace.json",
    "FetchSlide-v2": "repro/eval-bank-slide.json",
}


def require(condition, message):
    if not condition:
        raise ConfigError(message)


def validate_config(config):
    expected_sections = {
        "schema_version", "experiment", "execution", "environment", "demonstrations",
        "stages", "evaluation", "shared", "recording", "statistics", "methods",
    }
    require(set(config) == expected_sections, "Missing or unknown top-level configuration section")
    require(config["schema_version"] == 1, "Unsupported schema version")
    require(set(config["methods"]) == set(METHODS), "Exactly five target methods required")
    require(config["experiment"]["methods"] == list(METHODS), "Method order/set mismatch")
    require(not config["experiment"]["teacher_queries"], "Teacher queries outside scope")
    require(config["experiment"]["fixed_demonstrations"] and config["demonstrations"]["immutable"],
            "Fixed immutable demonstrations required")
    env = config["environment"]
    require(type(env.get('num_envs',1)) is int and env.get('num_envs',1)>0,
            'environment.num_envs must be a positive integer')
    require(type(env.get('seed_stride',10000)) is int and env.get('seed_stride',10000)>0,
            'environment.seed_stride must be a positive integer')
    require(env["id"] in TASK_DEMOS and env["horizon"] == 50, "Fetch task with fixed Main demos / 50-step protocol required")
    require(env["reward_type"] == "sparse", "Sparse reward required")
    require(env["bootstrap_mask"] == "one_minus_terminated", "TimeLimit must preserve bootstrap")
    demo_path, demo_hash = TASK_DEMOS[env["id"]]
    require(config["demonstrations"]["relative_to_data_root"] == demo_path, "Must use Main demonstrations")
    require(config["demonstrations"]["sha256"] == demo_hash, "Unexpected demonstration hash")
    require(config["evaluation"]["formal_bank_record"] == TASK_EVAL_BANKS[env["id"]],
            "Evaluation bank must be the one generated for this task")
    require(not config["demonstrations"]["additional_demo_her"], "Author code does not add HER to demos")
    require(config["demonstrations"]["pretraining_updates"] == 0, "No demonstration pretraining")
    require(config["shared"]["replay"]["her"]["strategy"] == "final" and
            config["shared"]["replay"]["her"]["relabels_per_original_transition"] == 1,
            "Preserve author final-goal, one-relabel HER protocol")
    require(config["recording"]["wandb"]["mode"] == "online", "W&B online logging required")
    require(config["evaluation"]["score_rule"] == "final_info_is_success", "Endpoint success rule changed")
    require(config["evaluation"]["episodes"] == 25, "Use 25 evaluation episodes")
    require(not config["evaluation"]["best_checkpoint_selection"], "Best-checkpoint selection forbidden")
    require(config["statistics"]["unit"] == "training_seed", "Do not pool eval episodes as training seeds")
    formal = config["stages"]["formal"]
    require(formal["seeds"] == [0, 1, 2, 3, 4], "Formal seeds must remain predeclared 0-4")
    require(formal["max_env_steps"] == 1000000, "Table 1 budget is exactly 1M training steps")
    for stage, settings in config["stages"].items():
        require(isinstance(settings["max_env_steps"], int) and settings["max_env_steps"] > 0,
                "Invalid step budget for " + stage)
        seeds = settings["seeds"]
        require(seeds and all(isinstance(s, int) for s in seeds) and len(set(seeds)) == len(seeds),
                "Invalid seed list for " + stage)
    for path, value in leaves(config):
        require(value is not None or path == "methods.td3.demo.path", "Unresolved null at " + path)
    for name, method in config["methods"].items():
        require(method["network"]["num_critics"] == (10 if name in ("sprede", "rlpd") else 2),
                "Wrong critic count for " + name)
        for key in ("actor_hidden_dims", "critic_hidden_dims"):
            require(all(isinstance(x, int) and x > 0 for x in method["network"][key]), "Invalid network widths")
        require(method["optimizer"]["actor_lr"] > 0 and method["optimizer"]["critic_lr"] > 0,
                "Learning rates must be explicit positive numbers")
        require(method["schedule"]["offline_actor_pretrain_updates"] == 0 and
                method["schedule"]["offline_critic_pretrain_updates"] == 0, "No pretraining in this comparison")
        sample = method["sampling"]
        require(sample["online"] > 0 and sample["demo"] >= 0, "Invalid sampling sizes")
        schedule = method["schedule"]
        require(schedule["mode"] in ("episode_end", "per_env_step"), "Unknown schedule mode")
        require(schedule["warmup_comparison"] in ("gt", "gte"), "Unknown warmup comparison")
        require(schedule["critic_rounds_per_trigger"] > 0 and schedule["actor_every_critic_rounds"] > 0,
                "Update counts must be positive")
        require(method["demo"]["enabled"] == (name != "td3"), "Wrong demo usage for " + name)
        if name == "td3":
            require(sample["demo"] == 0 and method["demo"]["path"] is None and
                    not method["demo"]["initialize_normalizer"] and
                    not method["demo"]["resample_every_update"], "TD3 demo/statistics leakage")
        else:
            require(sample["demo"] > 0 and method["demo"]["resample_every_update"], "Persistent demo sampling required")
    require(config["methods"]["sprede"]["loss"]["detach_weight"] is False, "Preserve SPReD-E weight gradient")
    require(config["methods"]["qfilter"]["loss"]["filter_q"] == "q1", "Q-filter must use a point estimate")
    require(config["methods"]["qfilter"]["loss"]["empty_mask_loss"] == 0, "Empty filter must be finite zero")
    require(config["methods"]["awac_r"]["loss"]["detach_weight"] is True, "AWAC weights must be detached")
    require(config["methods"]["rlpd"]["sampling"]["online"] == config["methods"]["rlpd"]["sampling"]["demo"],
            "RLPD needs symmetric sampling")
    require(config["methods"]["rlpd"]["network"]["critic_layer_norm"], "RLPD needs LayerNorm")
    rlpd_schedule = config["methods"]["rlpd"]["schedule"]
    require(rlpd_schedule["actor_every_critic_rounds"] == rlpd_schedule["critic_rounds_per_trigger"],
            "RLPD updates its actor once after the G critic rounds")
    return config


def load_config(path):
    return validate_config(load_yaml(path))


def resolve_method(config, method, stage="formal"):
    """Resolve references only; never load data, normalizers, environments, or agents."""
    require(method in METHODS and stage in config["stages"], "Unknown method/stage")
    result = {key: copy.deepcopy(config[key]) for key in (
        "experiment", "execution", "environment", "evaluation", "shared", "recording", "statistics")}
    result["method"] = method
    result["parameters"] = copy.deepcopy(config["methods"][method])
    result["stage"] = stage
    result["stage_settings"] = copy.deepcopy(config["stages"][stage])
    result["demonstrations"] = copy.deepcopy(config["demonstrations"]) if method != "td3" else None
    return result


def expected_counters(config, method, steps):
    """Count scheduled rounds from the declared protocol, without agent execution."""
    schedule = config["methods"][method]["schedule"]
    horizon = config["environment"]["horizon"]
    threshold = schedule["warmup_threshold"]
    if schedule["mode"] == "episode_end":
        rows_per_episode = horizon * (1 + config["shared"]["replay"]["her"]["relabels_per_original_transition"])
        first_episode = (threshold // rows_per_episode + 1 if schedule['warmup_comparison'] == 'gt'
                         else max(1, (threshold + rows_per_episode - 1) // rows_per_episode))
        triggers = max(0, steps // horizon - first_episode + 1)
        first_step = first_episode * horizon
    else:
        first_step = threshold + (schedule["warmup_comparison"] == "gt")
        triggers = max(0, steps - first_step + 1)
    critics = triggers * schedule["critic_rounds_per_trigger"]
    actors = critics // schedule["actor_every_critic_rounds"]
    targets = actors if schedule["target_every"] == "actor_update" else critics
    return {"first_update_env_step": first_step, "critic_update_rounds": critics,
            "actor_updates": actors, "target_updates": targets,
            "temperature_updates": actors if method == "rlpd" else 0,
            "note": "A round updates the method's full critic set; not a count of individual critic optimizers."}


def validate_provenance(config, protocol):
    records = []
    for path, value in leaves(config):
        matches = [r for r in protocol["bindings"] if fnmatch.fnmatchcase(path, r["selector"])]
        require(bool(matches), "No provenance for " + path)
        selected = max(matches, key=lambda r: len(r["selector"].replace("*", "")))
        require(selected["status"] in protocol["allowed_statuses"], "Unknown evidence status")
        require(all(source in protocol["sources"] for source in selected["sources"]), "Unknown evidence source")
        records.append({"path": path, "selected_value": value, "status": selected["status"],
                        "sources": selected["sources"], "reason": selected["reason"]})
    paths = dict(leaves(config))
    for decision in protocol["decisions"]:
        require(decision["selected_ref"] in paths, "Bad decision reference: " + decision["id"])
    return records


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
