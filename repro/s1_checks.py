"""S1 data/protocol audits only. No agent or training entry point is imported."""

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np

from repro.checks import write_json, sha256
from repro.config import (ConfigError, METHODS, UniqueLoader, expected_counters,
                          file_hash, load_config, load_yaml, resolve_method,
                          validate_config, validate_provenance)


class DemonstrationUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy", "numpy.core.multiarray", "numpy._core.multiarray") and name in (
                "ndarray", "dtype", "_reconstruct", "scalar"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError("Unsupported pickle global: {}.{}".format(module, name))


AUTHOR_DIR = Path("third_party/spred_author")


def author_path(relative):
    """Author-repo files moved under third_party/spred_author/ on 2026-12-08 (SPReD.py stays at the root
    because training imports it). Hashes are unchanged; only the location moved."""
    path = Path(relative)
    return path if path.exists() else AUTHOR_DIR/relative


def make_env(name):
    import gymnasium as gym
    import gymnasium_robotics
    if name not in gym.registry:
        gymnasium_robotics.register_robotics_envs()
    return gym.make(name)


def data_check(path, env_name, output):
    expected = "ee5639bfd22a6530684f11dfc73dfc60539ec98fe7f0773fe81895da89deb15e"
    path = Path(path)
    if sha256(path) != expected:
        raise ValueError("Main FetchPush data hash mismatch; do not deserialize")
    with path.open("rb") as stream:
        data = DemonstrationUnpickler(stream).load()
    assert isinstance(data, list) and len(data) == 5000
    assert all(isinstance(row, tuple) and len(row) == 6 for row in data)
    arrays = [np.asarray([row[j] for row in data]) for j in range(6)]
    states, actions, rewards, next_states, goals, terminals = arrays
    for values, shape in zip(arrays, [(5000,25), (5000,4), (5000,), (5000,25), (5000,3), (5000,)]):
        assert values.shape == shape and np.isfinite(values).all()
    assert terminals.dtype == bool and not terminals.any()
    assert actions.min() >= -1 and actions.max() <= 1
    boundaries = [0] + [i + 1 for i in range(4999) if not (
        np.array_equal(next_states[i], states[i + 1]) and np.array_equal(goals[i], goals[i + 1]))] + [5000]
    lengths = np.diff(boundaries)
    assert len(lengths) == 100 and np.all(lengths == 50)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        assert np.all(goals[start:end] == goals[start])
        assert np.array_equal(next_states[start:end-1], states[start+1:end])
    env = make_env(env_name)
    try:
        base = env.unwrapped
        assert env.spec.max_episode_steps == 50 and base.distance_threshold == 0.05
        recomputed = base.compute_reward(next_states[:,3:6], goals, {})
        assert np.array_equal(recomputed, rewards)
        final_indices = np.asarray(boundaries[1:]) - 1
        final_success = base._is_success(next_states[final_indices,3:6], goals[final_indices])
        assert int(final_success.sum()) == 20
        assert not base.compute_terminated(next_states[:,3:6], goals, {})
        assert not base.compute_truncated(next_states[:,3:6], goals, {})
        legacy_reward = base.compute_reward(states[:,3:6], goals, {})
        relabelled_goals = np.empty_like(goals)
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            relabelled_goals[start:end] = next_states[end-1,3:6]
        her_current = base.compute_reward(states[:,3:6], relabelled_goals, {})
        her_next = base.compute_reward(next_states[:,3:6], relabelled_goals, {})
        assert np.all(her_next[final_indices] == 0)
    finally:
        env.close()
    # Extract only the two known pure author functions; never import the entry point.
    tree = ast.parse(author_path("Standard_test.py").read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("update", "finalize")]
    assert len(functions) == 2
    namespace = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "author-normalizer-functions", "exec"), namespace)
    references = {}
    for label, values in [("state",states), ("goal",goals)]:
        aggregate = (0, np.zeros(values.shape[1]), np.zeros(values.shape[1]))
        for value in values:
            aggregate = namespace["update"](aggregate, value)
        mean, variance, _ = namespace["finalize"](aggregate)
        assert np.allclose(mean, values.mean(axis=0), atol=1e-12, rtol=1e-12)
        assert np.allclose(variance, values.var(axis=0,ddof=0), atol=1e-12, rtol=1e-12)
        references[label] = {"count": aggregate[0], "mean": mean.tolist(),
                             "M2": aggregate[2].tolist(), "std": np.sqrt(variance).tolist()}
    data_root = Path(os.environ["SPRED_DATA_ROOT"])
    variants = {}
    for quality in ("poor", "suboptimal", "expert"):
        variant = data_root / "DemoQuality" / ("FetchPush-v2_" + quality + ".pkl")
        variants[quality] = {"sha256":sha256(variant), "identical_to_main":sha256(variant)==expected}
    result = {
        "status":"PASS", "stage":"s1", "path":str(path.resolve()), "bytes":path.stat().st_size,
        "sha256":expected, "env_id":env_name, "transitions":5000,
        "schema":[{"field":name,"shape":list(values.shape[1:]),"dtype":str(values.dtype)}
                  for name,values in zip(["state","action","reward","next_state","desired_goal","terminated"],arrays)],
        "episodes":{"count":100,"horizon":50,"boundary_source":"inferred_from_exact_state_and_goal_continuity_not_explicit_ids",
                    "boundaries":boundaries,"final_success_count":20,"final_success_rate":0.2},
        "reward_counts":{"minus_one":int((rewards==-1).sum()),"zero":int((rewards==0).sum())},
        "all_finite":True,"all_terminal_flags_false":True,
        "reward_recomputed_with_locked_env":{"next_achieved_goal_mismatches":int((recomputed!=rewards).sum()),
                                             "current_achieved_goal_mismatches":int((legacy_reward!=rewards).sum())},
        "her_semantics_probe":{"goal_strategy":"same_episode_final_next_achieved_goal",
                               "current_vs_next_reward_mismatches":int((her_current!=her_next).sum()),
                               "next_achieved_goal_final_rows_all_reward_zero":True,
                               "actual_replay_or_dataset_augmented":False},
        "actions":{"minimum":float(actions.min()),"maximum":float(actions.max()),
                   "exact_bound_component_fraction":float((np.abs(actions)==1).mean())},
        "normalizer_reference_for_demo_methods_only":references,
        "td3_must_not_consume_reference":True,"ablation_variants":variants,
        "source_agent_entrypoint_imported":False,"training_env_interactions":0,"diagnostic_env_step_calls":0,
    }
    write_json(output,result)
    return result


def eval_bank_check(config, output):
    banks=[]
    interactions=0
    for seed in config["stages"]["formal"]["seeds"]:
        env=make_env(config["environment"]["id"])
        try:
            env.reset(seed=seed+config["evaluation"]["seed_offset"])
            episodes=[]
            for episode in range(config["evaluation"]["episodes"]):
                obs,_=env.reset()
                initial={k:v.copy() for k,v in obs.items()}
                rng=json.dumps(env.unwrapped.np_random.bit_generator.state,sort_keys=True)
                for step in range(50):
                    _,_,terminated,truncated,_=env.step(np.zeros(4,dtype=np.float32))
                    interactions+=1
                    assert not terminated and bool(truncated)==(step==49)
                    assert json.dumps(env.unwrapped.np_random.bit_generator.state,sort_keys=True)==rng
                episodes.append({"index":episode,"observation_sha256":hashlib.sha256(initial["observation"].tobytes()).hexdigest(),
                                 "desired_goal":initial["desired_goal"].tolist(),
                                 "achieved_goal":initial["achieved_goal"].tolist()})
            banks.append({"training_seed":seed,"evaluation_seed":seed+config["evaluation"]["seed_offset"],"episodes":episodes})
        finally:
            env.close()
    result={"status":"PASS","environment":config["environment"]["id"],
            "reset_rule":config["evaluation"]["reset_rule"],"scope":config["evaluation"]["bank_scope"],
            "step_rng_unchanged_for_zero_action_probe":True,
            "diagnostic_env_interactions":interactions,"training_env_interactions":0,
            "not_a_policy_performance_evaluation":True,"banks":banks}
    write_json(output,result)
    return result


def rejection_probes(config):
    probes={}
    for name,mutate in [
        ("td3_demo_statistics",lambda c:c["methods"]["td3"]["demo"].update(initialize_normalizer=True)),
        ("missing_learning_rate",lambda c:c["methods"]["awac_r"]["optimizer"].update(actor_lr=None)),
        ("qfilter_mislabelled_ensemble",lambda c:c["methods"]["qfilter"]["network"].update(num_critics=10)),
        ("offline_wandb_fallback",lambda c:c["recording"]["wandb"].update(mode="offline")),
        ("ablation_dataset",lambda c:c["demonstrations"].update(relative_to_data_root="DemoQuality/FetchPush-v2_expert.pkl")),
    ]:
        changed=copy.deepcopy(config);mutate(changed)
        try: validate_config(changed)
        except (ConfigError,TypeError): probes[name]="rejected"
        else: raise AssertionError("Invalid config was accepted: "+name)
    import yaml
    try: yaml.load("duplicate: 1\nduplicate: 2\n",Loader=UniqueLoader)
    except ConfigError: probes["duplicate_yaml_key"]="rejected"
    else: raise AssertionError("Duplicate key accepted")
    return probes


def protocol_check(config_path, protocol_path, output):
    config=load_config(config_path);protocol=load_yaml(protocol_path)
    provenance=validate_provenance(config,protocol)
    data=json.loads(Path("repro/data-manifest.json").read_text())
    bank=json.loads(Path(config["evaluation"]["formal_bank_record"]).read_text())
    assert data["status"]==bank["status"]=="PASS"
    assert data["sha256"]==config["demonstrations"]["sha256"]
    assert bank["reset_rule"]==config["evaluation"]["reset_rule"]
    assert bank["scope"]==config["evaluation"]["bank_scope"]
    assert [b["training_seed"] for b in bank["banks"]]==config["stages"]["formal"]["seeds"]
    for entry in bank["banks"]:
        assert entry["evaluation_seed"]==entry["training_seed"]+config["evaluation"]["seed_offset"]
        assert len(entry["episodes"])==config["evaluation"]["episodes"]
    original=json.loads(Path("artifacts/s0/source-before.json").read_text())
    assert all(file_hash(author_path(p))==h for p,h in original["tracked_sha256"].items())
    env_manifest=json.loads(Path("repro/env-manifest.json").read_text())
    sources=json.loads(Path("repro/source-manifest.json").read_text())
    for entry in sources["baseline_code"]:
        content=Path(entry["local_path"]).read_bytes()
        assert file_hash(entry["local_path"])==entry["sha256"]
        assert hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest()==entry["blob"]
    for entry in sources["baseline_papers"]:
        assert file_hash(entry["local_path"])==entry["sha256"]
    for package,field in [("mujoco","mujoco_version"),("gymnasium","gymnasium_version"),("gymnasium-robotics","robotics_version")]:
        assert env_manifest["packages"][package]==config["environment"][field]
    td3=resolve_method(config,"td3")
    assert td3["demonstrations"] is None and td3["parameters"]["demo"]["path"] is None
    resolved=Path(output).parent/"resolved-methods";resolved.mkdir(parents=True,exist_ok=True)
    import yaml
    for method in METHODS:
        (resolved/(method+".yaml")).write_text(yaml.safe_dump(resolve_method(config,method),sort_keys=False))
    planned=[]
    for method in config["experiment"]["methods"]:
        for seed in config["stages"]["formal"]["seeds"]:
            planned.append({"method":method,"training_seed":seed,"max_env_steps":1000000,
                            "config_sha256":file_hash(config_path),"state":"PLANNED_NOT_STARTED"})
    write_json(Path(output).parent/"formal-run-preview.json",{"training_started":False,"runs":planned})
    references={method:expected_counters(config,method,1000000) for method in METHODS}
    assert expected_counters(config,"sprede",10000)["critic_update_rounds"]==196
    assert references["sprede"]["critic_update_rounds"]==39796
    result={"status":"PASS_WITH_DISCLOSED_ASSUMPTIONS","stage":"s1",
            "config":str(config_path),"config_sha256":file_hash(config_path),
            "protocol_sha256":file_hash(protocol_path),
            "source_manifest_sha256":file_hash("repro/source-manifest.json"),
            "verified_official_source_files":len(sources["baseline_code"]),
            "provenance_leaf_count":len(provenance),"provenance":provenance,
            "data_manifest_sha256":file_hash("repro/data-manifest.json"),
            "eval_bank_sha256":file_hash(config["evaluation"]["formal_bank_record"]),
            "td3_resolved_config_excludes_demo_data_and_statistics":True,
            "td3_training_implementation_verified":False,
            "counter_reference_at_1m":references,"rejection_probes":rejection_probes(config),
            "planned_formal_runs":len(planned),"training_env_interactions":0,
            "fidelity_gaps":protocol["fidelity_gaps"],
            "ready_for_s2":True,"ready_for_formal_training":False,
            "source_code_modified":False}
    write_json(output,result)
    return result


def publish_protocol_audit(result, config_path, protocol_path):
    """Publish an audit run/artifact, never a training or performance run."""
    import wandb
    assert os.environ.get("WANDB_MODE")=="online"
    entity=os.environ.get("WANDB_ENTITY") or wandb.Api(timeout=20).default_entity
    config=load_config(config_path)
    run=wandb.init(project=os.environ["WANDB_PROJECT"],entity=entity,mode="online",
                   job_type="protocol-audit",group="s1-protocol",
                   name="s1-fetchpush-"+result["config_sha256"][:10],
                   tags=["s1","not-training","disclosed-assumptions"],
                   config={"stage":"s1","is_training":False,"task_config":config,
                           "config_sha256":result["config_sha256"]},
                   settings=wandb.Settings(init_timeout=60))
    try:
        run.log({"audit/status_pass":1,"audit/fidelity_gap_count":len(result["fidelity_gaps"]),
                 "audit/training_env_steps":0,"data/demo_transitions":5000,
                 "data/demo_final_success_rate":0.2})
        run.summary["s1_status"]=result["status"]
        artifact=wandb.Artifact("fetchpush-s1-protocol",type="reproduction-protocol",
                                metadata={"config_sha256":result["config_sha256"],
                                          "status":result["status"],"training_started":False})
        for file in [config_path,protocol_path,"repro/data-manifest.json","repro/eval-bank.json",
                     "repro/source-manifest.json","repro/sources.md","repro/fidelity-gaps.md",
                     "repro/deviations.md","artifacts/s1/settings-comparison.md"]:
            artifact.add_file(file,name=str(file))
        run.log_artifact(artifact)
        record={"mode":"online","run_id":run.id,"url":run.url,
                "entity":run.entity,"project":run.project,"job_type":"protocol-audit",
                "training_run":False}
    finally:
        run.finish()
    deadline=time.monotonic()+60
    while True:
        remote=wandb.Api(timeout=20).run("{}/{}/{}".format(record["entity"],record["project"],record["run_id"]))
        rows=list(remote.scan_history(keys=["audit/status_pass","audit/training_env_steps"],page_size=10))
        artifacts=list(remote.logged_artifacts())
        if remote.summary.get("s1_status")==result["status"] and rows and artifacts:
            assert rows[-1]["audit/status_pass"]==1 and rows[-1]["audit/training_env_steps"]==0
            break
        if time.monotonic()>=deadline:
            raise RuntimeError("S1 audit uploaded; remote metrics/artifact readback still unverified")
        time.sleep(5)
    record.update(remote_readback_verified=True,artifacts=[a.name for a in artifacts])
    return record
