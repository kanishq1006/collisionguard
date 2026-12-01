from dataclasses import dataclass, field
from datetime import datetime
import logging
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import simpy

from collisionguard.conflict.calibration import IsotonicProbabilityCalibrator
from collisionguard.conflict.model import ConflictRiskClassifier
from collisionguard.conflict.overlap import compute_pairwise_overlap_features
from collisionguard.data.dataset import TaskRecord

logger = logging.getLogger(__name__)


@dataclass
class SimTask:
    """Task representation for discrete-event scheduling simulation."""

    task_id: str
    arrival_time: float  # hours from simulation epoch
    duration_hours: float  # processing duration in hours
    modified_files: List[str] = field(default_factory=list)
    repo_url: str = ""
    start_time: Optional[float] = None
    finish_time: Optional[float] = None
    delay_hours: float = 0.0


@dataclass
class SimulationMetrics:
    """Performance metrics aggregated over a completed simulation run."""

    tau: float
    total_tasks: int
    unmitigated_conflicts: int
    conflicts_avoided: int
    false_delay_incidents: int
    total_delay_hours: float
    mean_delay_hours: float
    max_delay_hours: float
    conflicts_avoided_pct: float
    eligible_arrivals: int = 0
    held_arrivals: int = 0

    @property
    def empirical_hold_rate(self) -> float:
        if self.eligible_arrivals <= 0:
            return 0.0
        return float(self.held_arrivals) / float(self.eligible_arrivals)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tau": self.tau,
            "total_tasks": self.total_tasks,
            "unmitigated_conflicts": self.unmitigated_conflicts,
            "conflicts_avoided": self.conflicts_avoided,
            "false_delay_incidents": self.false_delay_incidents,
            "total_delay_hours": self.total_delay_hours,
            "mean_delay_hours": self.mean_delay_hours,
            "max_delay_hours": self.max_delay_hours,
            "conflicts_avoided_pct": self.conflicts_avoided_pct,
            "eligible_arrivals": self.eligible_arrivals,
            "held_arrivals": self.held_arrivals,
            "empirical_hold_rate": self.empirical_hold_rate,
        }


def _get_task_times(t: Any) -> Tuple[datetime, datetime]:
    """Extract open and close/merge timestamps supporting both TaskRecord and generic representations."""
    t_open = getattr(t, "pr_created_at", getattr(t, "open_time", None))
    t_close = getattr(t, "pr_closed_at", getattr(t, "merge_time", None))

    if t_open is None:
        t_open = datetime(2025, 1, 1, 0, 0, 0)
    elif hasattr(t_open, "to_pydatetime"):
        t_open = t_open.to_pydatetime()

    if t_close is None:
        t_close = t_open
    elif hasattr(t_close, "to_pydatetime"):
        t_close = t_close.to_pydatetime()

    # Remove tzinfo for uniform subtraction
    if hasattr(t_open, "tzinfo") and t_open.tzinfo is not None:
        t_open = t_open.replace(tzinfo=None)
    if hasattr(t_close, "tzinfo") and t_close.tzinfo is not None:
        t_close = t_close.replace(tzinfo=None)

    return t_open, t_close


def prepare_sim_tasks(tasks: List[Any]) -> List[SimTask]:
    """Convert TaskRecord objects to SimTask instances sorted by open timestamp."""
    if not tasks:
        return []

    sorted_tasks = sorted(tasks, key=lambda t: _get_task_times(t)[0])
    epoch, _ = _get_task_times(sorted_tasks[0])

    sim_tasks: List[SimTask] = []
    for t in sorted_tasks:
        t_open, t_close = _get_task_times(t)
        arrival = max(0.0, (t_open - epoch).total_seconds() / 3600.0)
        dur = max(0.01, (t_close - t_open).total_seconds() / 3600.0)
        sim_tasks.append(
            SimTask(
                task_id=str(t.task_id),
                arrival_time=float(arrival),
                duration_hours=float(dur),
                modified_files=list(getattr(t, "modified_files", [])),
                repo_url=str(getattr(t, "repo_url", "")),
            )
        )
    return sim_tasks


class QueueScheduler:
    """Discrete-event queue scheduler with conflict prediction threshold gating."""

    def __init__(
        self,
        tau: float = 0.5,
        predictor: Optional[Callable[[SimTask, SimTask], float]] = None,
        pairwise_probs: Optional[Dict[Tuple[str, str], float]] = None,
        ground_truth_conflicts: Optional[Set[Tuple[str, str]]] = None,
        calibrator: Optional[IsotonicProbabilityCalibrator] = None,
        model: Optional[ConflictRiskClassifier] = None,
        task_footprints: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        """Initialize QueueScheduler.

        Args:
            tau: Probability threshold above which a task is held in queue.
            predictor: Callable returning P(Conflict | A, B).
            pairwise_probs: Optional precomputed dictionary mapping (id_A, id_B) -> prob.
            ground_truth_conflicts: Set of pairs that genuinely conflict if concurrent.
            calibrator: Fitted isotonic probability calibrator.
            model: Fitted ConflictRiskClassifier model.
            task_footprints: Precomputed Stage 1 candidate probability footprints.
        """
        self.tau = float(tau)
        self.predictor = predictor
        self.pairwise_probs = pairwise_probs or {}
        self.ground_truth_conflicts = ground_truth_conflicts
        self.calibrator = calibrator
        self.model = model
        self.task_footprints = task_footprints

    def _get_conflict_probability(self, task_a: SimTask, task_b: SimTask) -> float:
        """Query conflict model or precomputed lookup table, scoped strictly to same repo_url."""
        if task_a.repo_url != task_b.repo_url:
            return 0.0

        pair = (task_a.task_id, task_b.task_id)
        rev_pair = (task_b.task_id, task_a.task_id)

        raw_prob: float
        if pair in self.pairwise_probs:
            raw_prob = float(self.pairwise_probs[pair])
        elif rev_pair in self.pairwise_probs:
            raw_prob = float(self.pairwise_probs[rev_pair])
        elif self.model is not None and self.task_footprints is not None:
            footprint_a = self.task_footprints.get(task_a.task_id, {})
            footprint_b = self.task_footprints.get(task_b.task_id, {})
            feat = compute_pairwise_overlap_features(
                footprint_a,
                footprint_b,
                issue_text_similarity=0.0,
                repo_churn_14d=0.0,
                agent_heterogeneity=False,
                duration_overlap_hours=min(task_a.duration_hours, task_b.duration_hours),
            )
            raw_prob = float(self.model.predict_proba(feat.to_array().reshape(1, -1))[0])
        elif self.predictor is not None:
            raw_prob = float(self.predictor(task_a, task_b))
        else:
            files_a = set(task_a.modified_files)
            files_b = set(task_b.modified_files)
            raw_prob = 1.0 if bool(files_a & files_b) else 0.0

        if self.calibrator is not None:
            calibrated = self.calibrator.calibrate(np.array([raw_prob]))[0]
            return float(np.clip(calibrated, 0.0, 1.0))

        return float(np.clip(raw_prob, 0.0, 1.0))

    def _has_ground_truth_conflict(self, task_a: SimTask, task_b: SimTask) -> bool:
        """Evaluate if concurrent execution of same-repo A and B yields a merge conflict."""
        if task_a.repo_url != task_b.repo_url:
            return False

        pair = (task_a.task_id, task_b.task_id)
        rev_pair = (task_b.task_id, task_a.task_id)

        if self.ground_truth_conflicts is not None:
            return pair in self.ground_truth_conflicts or rev_pair in self.ground_truth_conflicts

        # Fallback: file intersection check
        return bool(set(task_a.modified_files) & set(task_b.modified_files))

    def run(self, tasks: List[SimTask] | List[TaskRecord]) -> SimulationMetrics:
        """Execute discrete-event simulation across task stream."""
        if not tasks:
            return SimulationMetrics(
                tau=self.tau,
                total_tasks=0,
                unmitigated_conflicts=0,
                conflicts_avoided=0,
                false_delay_incidents=0,
                total_delay_hours=0.0,
                mean_delay_hours=0.0,
                max_delay_hours=0.0,
                conflicts_avoided_pct=0.0,
            )

        sim_tasks: List[SimTask] = (
            prepare_sim_tasks(tasks) if isinstance(tasks[0], TaskRecord) else [
                SimTask(
                    task_id=t.task_id,
                    arrival_time=t.arrival_time,
                    duration_hours=t.duration_hours,
                    modified_files=list(t.modified_files),
                    repo_url=t.repo_url,
                )
                for t in tasks  # type: ignore
            ]
        )

        sim_tasks.sort(key=lambda t: t.arrival_time)
        env = simpy.Environment()

        active_tasks: Dict[str, SimTask] = {}
        waiting_queue: List[Tuple[SimTask, simpy.Event]] = []

        unmitigated_conflicts: Set[Tuple[str, str]] = set()
        conflicts_avoided: Set[Tuple[str, str]] = set()
        false_delays: Set[Tuple[str, str]] = set()
        delays: List[float] = []
        eligible_arrivals = 0
        held_arrivals = 0

        def pair_key(id_1: str, id_2: str) -> Tuple[str, str]:
            return tuple(sorted([id_1, id_2]))  # type: ignore

        def get_same_repo_active_tasks(incoming: SimTask) -> List[SimTask]:
            return [a for a in active_tasks.values() if a.repo_url == incoming.repo_url]

        def get_blocking_active_tasks(incoming: SimTask) -> List[SimTask]:
            blockers = []
            for active in get_same_repo_active_tasks(incoming):
                p = self._get_conflict_probability(active, incoming)
                if p >= self.tau:
                    blockers.append(active)
            return blockers

        def check_waiting_queue():
            # Release unblocked waiting tasks in FIFO order
            i = 0
            while i < len(waiting_queue):
                waiting_task, release_evt = waiting_queue[i]
                blockers = get_blocking_active_tasks(waiting_task)
                if not blockers:
                    waiting_queue.pop(i)
                    active_tasks[waiting_task.task_id] = waiting_task
                    release_evt.succeed()
                else:
                    i += 1

        def task_runner(task: SimTask):
            nonlocal eligible_arrivals, held_arrivals
            # Wait for arrival
            if env.now < task.arrival_time:
                yield env.timeout(task.arrival_time - env.now)

            same_repo_active = get_same_repo_active_tasks(task)
            if same_repo_active:
                eligible_arrivals += 1

            # Check if any active same-repo task triggers the hold gate
            blocking_active = get_blocking_active_tasks(task)
            if blocking_active:
                held_arrivals += 1
                for blocker in blocking_active:
                    pk = pair_key(blocker.task_id, task.task_id)
                    if self._has_ground_truth_conflict(blocker, task):
                        conflicts_avoided.add(pk)
                    else:
                        false_delays.add(pk)

                release_evt = env.event()
                waiting_queue.append((task, release_evt))
                yield release_evt
            else:
                active_tasks[task.task_id] = task

            # Task is now dispatched
            task.start_time = env.now
            delay = max(0.0, task.start_time - task.arrival_time)
            task.delay_hours = delay
            delays.append(delay)

            # Concurrent conflict check scoped strictly to active same-repo tasks
            for other_id, other_task in active_tasks.items():
                if other_id != task.task_id and other_task.repo_url == task.repo_url:
                    pk = pair_key(other_id, task.task_id)
                    if self._has_ground_truth_conflict(other_task, task):
                        unmitigated_conflicts.add(pk)

            # Execute task
            yield env.timeout(task.duration_hours)

            # Finish task
            task.finish_time = env.now
            active_tasks.pop(task.task_id, None)

            # Unblock any waiting tasks that are now clear
            check_waiting_queue()

        for st in sim_tasks:
            env.process(task_runner(st))

        env.run()

        total_delay = float(np.sum(delays)) if delays else 0.0
        mean_delay = float(np.mean(delays)) if delays else 0.0
        max_delay = float(np.max(delays)) if delays else 0.0

        n_avoided = len(conflicts_avoided)
        n_unmitigated = len(unmitigated_conflicts)
        total_conflict_opps = n_avoided + n_unmitigated
        avoided_pct = (n_avoided / total_conflict_opps * 100.0) if total_conflict_opps > 0 else 0.0

        return SimulationMetrics(
            tau=self.tau,
            total_tasks=len(sim_tasks),
            unmitigated_conflicts=n_unmitigated,
            conflicts_avoided=n_avoided,
            false_delay_incidents=len(false_delays),
            total_delay_hours=total_delay,
            mean_delay_hours=mean_delay,
            max_delay_hours=max_delay,
            conflicts_avoided_pct=avoided_pct,
            eligible_arrivals=eligible_arrivals,
            held_arrivals=held_arrivals,
        )


def simulate_sweep(
    tasks: List[SimTask] | List[TaskRecord],
    tau_values: Optional[List[float]] = None,
    predictor: Optional[Callable[[SimTask, SimTask], float]] = None,
    pairwise_probs: Optional[Dict[Tuple[str, str], float]] = None,
    ground_truth_conflicts: Optional[Set[Tuple[str, str]]] = None,
    calibrator: Optional[IsotonicProbabilityCalibrator] = None,
    model: Optional[ConflictRiskClassifier] = None,
    task_footprints: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[SimulationMetrics]:
    """Run simulation sweep across tau thresholds to compute the Pareto tradeoff frontier."""
    if tau_values is None:
        tau_values = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]

    results: List[SimulationMetrics] = []
    for tau in tau_values:
        scheduler = QueueScheduler(
            tau=tau,
            predictor=predictor,
            pairwise_probs=pairwise_probs,
            ground_truth_conflicts=ground_truth_conflicts,
            calibrator=calibrator,
            model=model,
            task_footprints=task_footprints,
        )
        res = scheduler.run(tasks)
        results.append(res)
    return results


def _run_single_random_hold_sim(
    tasks: List[SimTask] | List[TaskRecord],
    tau: float,
    p_hold: float,
    ground_truth_conflicts: Optional[Set[Tuple[str, str]]],
    seed: int,
) -> SimulationMetrics:
    """Execute one real SimPy run where incoming tasks with active same-repo peers hold w.p. p_hold."""
    rng = np.random.default_rng(seed)
    sim_tasks: List[SimTask] = (
        prepare_sim_tasks(tasks) if isinstance(tasks[0], TaskRecord) else [
            SimTask(
                task_id=t.task_id,
                arrival_time=t.arrival_time,
                duration_hours=t.duration_hours,
                modified_files=list(t.modified_files),
                repo_url=t.repo_url,
            )
            for t in tasks  # type: ignore
        ]
    )
    sim_tasks.sort(key=lambda t: t.arrival_time)

    checker = QueueScheduler(tau=tau, ground_truth_conflicts=ground_truth_conflicts)
    env = simpy.Environment()
    active_tasks: Dict[str, SimTask] = {}
    waiting_queue: List[Tuple[SimTask, Set[str], simpy.Event]] = []

    unmitigated_conflicts: Set[Tuple[str, str]] = set()
    conflicts_avoided: Set[Tuple[str, str]] = set()
    false_delays: Set[Tuple[str, str]] = set()
    delays: List[float] = []
    eligible_arrivals = 0
    held_arrivals = 0

    def pair_key(id_1: str, id_2: str) -> Tuple[str, str]:
        return tuple(sorted([id_1, id_2]))  # type: ignore

    def check_waiting_queue():
        i = 0
        while i < len(waiting_queue):
            waiting_task, blocker_ids, release_evt = waiting_queue[i]
            # Wait until the held-against same-repo blockers have finished
            if not any(bid in active_tasks for bid in blocker_ids):
                waiting_queue.pop(i)
                active_tasks[waiting_task.task_id] = waiting_task
                release_evt.succeed()
            else:
                i += 1

    def task_runner(task: SimTask):
        nonlocal eligible_arrivals, held_arrivals
        if env.now < task.arrival_time:
            yield env.timeout(task.arrival_time - env.now)

        same_repo_active = [a for a in active_tasks.values() if a.repo_url == task.repo_url]
        if same_repo_active:
            eligible_arrivals += 1

        if same_repo_active and p_hold > 0.0 and rng.random() < p_hold:
            held_arrivals += 1
            blocker_ids = {a.task_id for a in same_repo_active}
            for blocker in same_repo_active:
                pk = pair_key(blocker.task_id, task.task_id)
                if checker._has_ground_truth_conflict(blocker, task):
                    conflicts_avoided.add(pk)
                else:
                    false_delays.add(pk)
            release_evt = env.event()
            waiting_queue.append((task, blocker_ids, release_evt))
            yield release_evt
        else:
            active_tasks[task.task_id] = task

        task.start_time = env.now
        delay = max(0.0, task.start_time - task.arrival_time)
        task.delay_hours = delay
        delays.append(delay)

        for other_id, other_task in active_tasks.items():
            if other_id != task.task_id and other_task.repo_url == task.repo_url:
                pk = pair_key(other_id, task.task_id)
                if checker._has_ground_truth_conflict(other_task, task):
                    unmitigated_conflicts.add(pk)

        yield env.timeout(task.duration_hours)
        task.finish_time = env.now
        active_tasks.pop(task.task_id, None)
        check_waiting_queue()

    for st in sim_tasks:
        env.process(task_runner(st))
    env.run()

    n_avoided = len(conflicts_avoided)
    n_unmitigated = len(unmitigated_conflicts)
    total_opps = n_avoided + n_unmitigated
    avoided_pct = (n_avoided / total_opps * 100.0) if total_opps > 0 else 0.0

    return SimulationMetrics(
        tau=tau,
        total_tasks=len(sim_tasks),
        unmitigated_conflicts=n_unmitigated,
        conflicts_avoided=n_avoided,
        false_delay_incidents=len(false_delays),
        total_delay_hours=float(np.sum(delays)) if delays else 0.0,
        mean_delay_hours=float(np.mean(delays)) if delays else 0.0,
        max_delay_hours=float(np.max(delays)) if delays else 0.0,
        conflicts_avoided_pct=avoided_pct,
        eligible_arrivals=eligible_arrivals,
        held_arrivals=held_arrivals,
    )


def simulate_random_holding_baseline(
    tasks: List[SimTask] | List[TaskRecord],
    target_results: List[SimulationMetrics],
    ground_truth_conflicts: Optional[Set[Tuple[str, str]]] = None,
    seed: int = 42,
    n_seeds: int = 5,
) -> List[SimulationMetrics]:
    """Run matched real SimPy random-holding simulations averaged across `n_seeds` deterministic seeds."""
    random_metrics: List[SimulationMetrics] = []

    for idx, target in enumerate(target_results):
        if not tasks:
            random_metrics.append(
                SimulationMetrics(
                    tau=target.tau,
                    total_tasks=target.total_tasks,
                    unmitigated_conflicts=target.unmitigated_conflicts + target.conflicts_avoided,
                    conflicts_avoided=0,
                    false_delay_incidents=0,
                    total_delay_hours=target.total_delay_hours,
                    mean_delay_hours=target.mean_delay_hours,
                    max_delay_hours=target.max_delay_hours,
                    conflicts_avoided_pct=0.0,
                    eligible_arrivals=0,
                    held_arrivals=0,
                )
            )
            continue

        if target.eligible_arrivals > 0:
            p_hold = float(np.clip(target.held_arrivals / float(target.eligible_arrivals), 0.0, 1.0))
        else:
            p_hold = 1.0 if target.conflicts_avoided > 0 or target.false_delay_incidents > 0 else 0.0

        runs = [
            _run_single_random_hold_sim(
                tasks=tasks,
                tau=target.tau,
                p_hold=p_hold,
                ground_truth_conflicts=ground_truth_conflicts,
                seed=seed + idx * 100 + s,
            )
            for s in range(max(1, n_seeds))
        ]

        avg_unmit = int(round(float(np.mean([r.unmitigated_conflicts for r in runs]))))
        avg_avoid = int(round(float(np.mean([r.conflicts_avoided for r in runs]))))
        avg_false = int(round(float(np.mean([r.false_delay_incidents for r in runs]))))
        avg_tot_d = float(np.mean([r.total_delay_hours for r in runs]))
        avg_mean_d = float(np.mean([r.mean_delay_hours for r in runs]))
        avg_max_d = float(np.mean([r.max_delay_hours for r in runs]))
        avg_pct = float(np.mean([r.conflicts_avoided_pct for r in runs]))
        avg_elig = int(round(float(np.mean([r.eligible_arrivals for r in runs]))))
        avg_held = int(round(float(np.mean([r.held_arrivals for r in runs]))))

        random_metrics.append(
            SimulationMetrics(
                tau=target.tau,
                total_tasks=runs[0].total_tasks,
                unmitigated_conflicts=avg_unmit,
                conflicts_avoided=avg_avoid,
                false_delay_incidents=avg_false,
                total_delay_hours=avg_tot_d,
                mean_delay_hours=avg_mean_d,
                max_delay_hours=avg_max_d,
                conflicts_avoided_pct=avg_pct,
                eligible_arrivals=avg_elig,
                held_arrivals=avg_held,
            )
        )

    return random_metrics
