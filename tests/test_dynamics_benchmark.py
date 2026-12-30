from unittest.mock import Mock

import pytest


def test_gpu_solver_setup_preserves_the_numpy_feedback_path():
    from frc_rebuilt.rl.vec_env import VecEnvCfg, configure_gpu_solver
    assert not VecEnvCfg().gpu_solver
    ctx = Mock()
    configure_gpu_solver(ctx)
    ctx.enable_ccd.assert_called_once_with(False)
    ctx.set_broadphase_type.assert_called_once_with("GPU")
    ctx.enable_gpu_dynamics.assert_called_once_with(True)
    ctx.set_gpu_found_lost_aggregate_pairs_capacity.assert_called_once_with(65536)
    ctx.enable_fabric.assert_not_called()


@pytest.mark.parametrize("gpu,heap,ok", [(False,0,True),(True,1024,True),
                                         (False,1024,False),(True,0,False)])
def test_solver_needs_runtime_evidence(gpu, heap, ok):
    from scripts.rl.benchmark_dynamics import check_solver
    status = dict(gpu=gpu, solver_bytes=heap, broadphase="GPU" if gpu else "MBP",
                  solver="TGS", bodies=504, readback=True, hz=240)
    if ok:
        check_solver(status, gpu)
    else:
        with pytest.raises(RuntimeError):
            check_solver(status, gpu)


@pytest.mark.parametrize("bad", [
    "PhysX error: the simulation will miss interactions",
    "[Error] [omni.physx.plugin] out of memory",
    "Traceback (most recent call last)",
    "DYNAMICS_FAILED",
])
def test_solver_log_rejects_invalid_runs_even_with_a_pass_marker(bad):
    from scripts.rl.compare_dynamics import check_log
    with pytest.raises(ValueError):
        check_log(f"DYNAMICS_PASS {{}}\n{bad}")


def test_solver_log_requires_completion():
    from scripts.rl.compare_dynamics import check_log
    with pytest.raises(ValueError):
        check_log("SOLVER {}")
    check_log("SOLVER {}\nDYNAMICS_PASS {}\n")
