import os
import math
import random
import argparse
import logging
import pickle
import zlib
from collections import deque, Counter
from typing import Dict, Tuple, Optional

import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

logging.basicConfig(
    filename='asi_system_v3.log',  # relative path, saves in current directory
    level=logging.INFO,
    format='%(asctime)s:%(levelname)s:%(message)s'
)
logger = logging.getLogger(__name__)


# ==============================
# Custom Loss (yours, on a Huber base instead of MSE)
# ==============================
def custom_loss(y_true, y_pred):
    base = tf.keras.losses.Huber()(y_true, y_pred)
    p = tf.nn.softmax(y_pred, axis=1)
    entropy = -tf.reduce_mean(tf.reduce_sum(p * tf.math.log(p + 1e-10), axis=1))
    return base + 0.02 * entropy


# ==============================
# Meta-Learning Reinforcement Learner
# ==============================
class MetaReinforcementLearner:
    def __init__(self, state_size: int, action_size: int):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.gamma = 0.99
        self.learning_rate = 1e-3
        self.min_learning_rate = 5e-6
        self.max_learning_rate = 1e-2
        self.lr_decay = 0.999
        self.epsilon_initial = 1.0
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.exploration_decay_rate = 0.0004   # per TRAINING STEP (fix 10)
        self.train_steps = 0
        self.target_sync_every = 500
        self.curiosity = 0.05
        self.previous_total_reward = None
        self.model = self._build_model()
        self.target_model = self._build_model()      # Double DQN (fix 10)
        self.target_model.set_weights(self.model.get_weights())

    def _build_model(self):
        inputs = tf.keras.Input(shape=(self.state_size,))
        x = tf.keras.layers.Dense(128, activation='relu')(inputs)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        outputs = tf.keras.layers.Dense(self.action_size, activation='linear')(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        opt = tf.keras.optimizers.Adam(learning_rate=self.learning_rate, clipnorm=1.0)
        model.compile(loss=custom_loss, optimizer=opt)
        return model

    def remember(self, state, action, reward, next_state, done):
        priority = abs(reward) + 0.05          # priorities now vary (fix 4)
        self.memory.append((state, action, reward, next_state, done, priority))

    def act(self, state, force_random: bool = False) -> int:
        if force_random or random.random() <= self.epsilon:
            return random.randint(0, self.action_size - 1)
        q = self.model(state.reshape(1, -1).astype(np.float32), training=False).numpy()
        return int(np.argmax(q[0]))

    def replay(self, batch_size: int):
        if len(self.memory) < batch_size:
            return None
        priorities = np.array([e[5] for e in self.memory], dtype=np.float64) + 1e-3
        probs = priorities / priorities.sum()
        idx = np.random.choice(len(self.memory), batch_size, p=probs, replace=False)
        batch = [self.memory[i] for i in idx]
        states = np.array([e[0] for e in batch], dtype=np.float32)
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch], dtype=np.float32)
        next_states = np.array([e[3] for e in batch], dtype=np.float32)
        dones = np.array([e[4] for e in batch], dtype=np.float32)

        # Double DQN: online picks the action, target evaluates it (fix 10)
        q_next_online = self.model(next_states, training=False).numpy()
        best = np.argmax(q_next_online, axis=1)
        q_next_target = self.target_model(next_states, training=False).numpy()
        targets = rewards + self.gamma * q_next_target[np.arange(batch_size), best] * (1 - dones)

        q = self.model(states, training=False).numpy()
        q[np.arange(batch_size), actions] = targets
        loss = self.model.train_on_batch(states, q)

        self.train_steps += 1
        if self.train_steps % self.target_sync_every == 0:
            self.target_model.set_weights(self.model.get_weights())
        self.epsilon = max(self.epsilon_min,
                           self.epsilon_initial * math.exp(-self.exploration_decay_rate * self.train_steps))
        return float(loss)

    def update_learning_rate(self, total_reward: float):
        """Single LR-adjustment path — called once per episode (fix 7)."""
        if self.previous_total_reward is not None:
            if total_reward > self.previous_total_reward:
                self.learning_rate = min(self.learning_rate * 1.001, self.max_learning_rate)
            else:
                self.learning_rate = max(self.learning_rate * self.lr_decay, self.min_learning_rate)
            self.model.optimizer.learning_rate.assign(self.learning_rate)
        self.previous_total_reward = total_reward

    def intrinsic_reward(self, state, next_state):
        """Curiosity — correct arguments (fix 5), capped so it can't dominate."""
        return float(min(self.curiosity * np.linalg.norm(next_state - state), 0.1))


# ==============================
# Goal Management System (fix 9: verified achievement, no hidden ops)
# ==============================
class GoalManager:
    GOAL_SPECS = {
        'Increase System Balance':           ('system_balance',    0.50, 0.60),
        'Enhance Entanglement':              ('entanglement',      0.50, 0.60),
        'Enhance Biological Regeneration':   ('energy_stability',  0.50, 0.60),
        'Expand Sensory Range':              ('quantum_coherence', 0.50, 0.60),
        'Optimize Cognitive Function':       ('memory_utilization', 0.20, 0.30),
    }   # goal: (metric, set-below, achieved-above)

    def __init__(self):
        self.current_goals = []
        self.goal_history = []

    def evaluate_performance(self, metrics: Dict):
        for goal, (metric, low, _) in self.GOAL_SPECS.items():
            if metrics.get(metric, 1.0) < low:
                self.set_goal(goal)

    def check_achievements(self, metrics: Dict) -> int:
        """Achieve a goal only when its metric actually recovered."""
        achieved = 0
        for goal in list(self.current_goals):
            metric, _, high = self.GOAL_SPECS[goal]
            if metrics.get(metric, 0.0) >= high:
                self.achieve_goal(goal)
                achieved += 1
        return achieved

    def set_goal(self, goal: str):
        if goal not in self.current_goals:
            self.current_goals.append(goal)
            logger.info(f"New goal set: {goal}")

    def achieve_goal(self, goal: str):
        if goal in self.current_goals:
            self.current_goals.remove(goal)
            self.goal_history.append(goal)
            logger.info(f"Goal achieved: {goal}")

    def get_current_goals(self):
        return self.current_goals


# ==============================
# Self-Repair Mechanism
# ==============================
class SelfRepairSystem:
    def __init__(self):
        self.fault_history = []

    def detect_faults(self, system_state: Dict):
        faults = []
        if not np.isfinite(system_state['energy']):
            faults.append('Energy value is not finite')
        if not np.isfinite(system_state.get('state_norm', 1.0)) or system_state.get('state_norm', 1.0) <= 0:
            faults.append('Quantum state norm invalid')
        if faults:
            self.fault_history.extend(faults)
            logger.warning(f"Faults detected: {faults}")
            self.repair_faults(faults, system_state)

    def repair_faults(self, faults: list, system_state: Dict):
        for fault in faults:
            if fault == 'Energy value is not finite':
                system_state['energy'] = 50.0
                logger.info("Energy value reset to 50")
            elif fault == 'Quantum state norm invalid':
                system_state['reset_state'] = True
                logger.info("Quantum state flagged for reinitialization")


# ==============================
# Quantum Memory (compression + priority kept; coherence fixed)
# ==============================
class QuantumMemory:
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.state_memory = deque(maxlen=capacity)
        self.success_patterns = {}
        self.coherence_history = []
        self.success_threshold = 0.8   # reward>0 was meaningless when all>0

    def store(self, quantum_state: np.ndarray, reward: float, metrics: Dict):
        if not isinstance(quantum_state, np.ndarray) or quantum_state.ndim != 1:
            raise TypeError("quantum_state must be a 1-D NumPy array.")
        coherence = self._calculate_coherence(quantum_state)
        data = {
            'state': quantum_state.astype(np.complex128),
            'reward': float(reward),
            'metrics': metrics,
            'coherence': coherence,
            'state_hash': self._hash_state(quantum_state),
        }
        self.state_memory.append(zlib.compress(pickle.dumps(data)))
        if reward > self.success_threshold:
            self.success_patterns[data['state_hash']] = self.success_patterns.get(data['state_hash'], 0) + 1
        self.coherence_history.append(coherence)

    def store_pattern(self, quantum_state: np.ndarray, tag: str):
        """Existed only as a phantom call before (fix 8)."""
        self.store(quantum_state, 1.0 if tag == 'success' else 0.0, {'tag': tag})

    def _calculate_coherence(self, state: np.ndarray) -> float:
        """Normalized l1-coherence (fix 2). Pure-state von Neumann entropy is
        identically 0 — it produced your 1e-16 flatline."""
        a = np.abs(state)
        n = a.sum() ** 2 - 1.0
        return float(max(0.0, n) / (len(state) - 1))

    def _hash_state(self, state: np.ndarray) -> str:
        return str(np.round(np.abs(state), 2).tolist())

    def prune_patterns(self, threshold: int = 10):
        remove = {k for k, c in self.success_patterns.items() if c < threshold}
        for k in remove:
            del self.success_patterns[k]
        if remove:
            self.state_memory = deque(
                (d for d in self.state_memory
                 if pickle.loads(zlib.decompress(d))['state_hash'] not in remove),
                maxlen=self.capacity)
            logger.info(f"Pruned {len(remove)} low-frequency patterns.")

    def selective_store(self, quantum_state: np.ndarray, reward: float, metrics: Dict):
        self.store(quantum_state, reward, metrics)

    def get_similar_successful_state(self, current_state: np.ndarray) -> Optional[np.ndarray]:
        if not self.success_patterns:
            return None
        best, best_sim = None, -1.0
        # scan a bounded window for speed
        for compressed in list(self.state_memory)[-200:]:
            data = pickle.loads(zlib.decompress(compressed))
            if data['reward'] > self.success_threshold:
                sim = float(np.dot(np.abs(current_state), np.abs(data['state'])))
                if sim > best_sim:
                    best_sim, best = sim, data['state']
        return best

    @property
    def utilization(self) -> float:
        return len(self.state_memory) / self.capacity


# ==============================
# Enhanced Quantum Processor — single merged class (fix 1)
# ==============================
class EnhancedQuantumProcessor:
    def __init__(self, n_qubits: int = 3):
        self.n_qubits = n_qubits
        self.dimension = 2 ** n_qubits
        self.h_matrix = self._create_hadamard_matrix()
        self.entanglement_matrix = self._create_entanglement_matrix()
        self.phase_matrix = np.diag(np.exp(1j * np.pi / 4 * np.arange(self.dimension)))
        self.swap_matrix = self._create_swap_matrix()
        self.memory = QuantumMemory(capacity=10000)
        self.state_vector = self._initialize_state()

    def _initialize_state(self) -> np.ndarray:
        state = np.zeros(self.dimension, dtype=np.complex128)
        state[0] = 1.0
        return state

    def reset_state(self):
        self.state_vector = self._initialize_state()

    def _create_hadamard_matrix(self) -> np.ndarray:
        h1 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
        h = h1
        for _ in range(self.n_qubits - 1):
            h = np.kron(h, h1)
        return h

    def _create_entanglement_matrix(self) -> np.ndarray:
        """Unitary rotation blocks — the trace-normalized random matrix
        crushed the state norm (original crash/1e-16 source)."""
        m = np.eye(self.dimension, dtype=np.complex128)
        for i in range(0, self.dimension - 1, 2):
            m[i, i] = m[i + 1, i + 1] = 1 / np.sqrt(2)
            m[i, i + 1] = 1 / np.sqrt(2)
            m[i + 1, i] = -1 / np.sqrt(2)
        return m

    def _create_swap_matrix(self) -> np.ndarray:
        m = np.eye(self.dimension, dtype=np.complex128)
        for i in range(0, self.dimension - 1, 2):
            m[i:i + 2, i:i + 2] = np.array([[0, 1], [1, 0]])
        return m

    def apply_operation(self, operation_type: str):
        if operation_type == "entangle":
            self.state_vector = self.entanglement_matrix @ self.state_vector
        elif operation_type == "superposition":
            self.state_vector = self.h_matrix @ self.state_vector
        elif operation_type == "phase":
            self.state_vector = self.phase_matrix @ self.state_vector
        elif operation_type == "swap":
            self.state_vector = self.swap_matrix @ self.state_vector
        elif operation_type == "memory_recall":
            successful = self.memory.get_similar_successful_state(self.state_vector)
            if successful is not None:
                self.state_vector = 0.7 * self.state_vector + 0.3 * successful
        elif operation_type == "external_influence":
            self.state_vector = self.simulate_external_influence(self.state_vector)
        else:
            raise ValueError(f"Undefined operation type: {operation_type}")
        norm = np.linalg.norm(self.state_vector)
        if norm > 0 and np.isfinite(norm):
            self.state_vector = self.state_vector / norm
        else:
            self.reset_state()
            logger.warning("State vector invalid — reinitialized.")

    def simulate_external_influence(self, state: np.ndarray) -> np.ndarray:
        transformation = (np.random.rand(self.dimension, self.dimension)
                          + 1j * np.random.rand(self.dimension, self.dimension))
        new_state = transformation @ state
        n = np.linalg.norm(new_state)
        return new_state / n if n > 0 else state

    def quantum_resonance_amplifier(self, quantum_state: np.ndarray,
                                    energy_level: float) -> Tuple[np.ndarray, float]:
        """Fixed (8): both branches defined, store_pattern exists, returns
        (state, energy_adjustment)."""
        resonance_strength = float(np.mean(np.abs(quantum_state)))
        entanglement = self.get_entanglement_measure()
        if resonance_strength > 0.7:
            out_state = self._enhance_resonance(quantum_state)
            optimal_energy = 45.0 + entanglement * 5.0
            energy_adjustment = float(np.clip((optimal_energy - energy_level) * 0.1, -5.0, 5.0))
            self.memory.store_pattern(out_state, 'success')
        else:
            out_state = self._explore_quantum_space(quantum_state)
            energy_adjustment = 0.0
            self.memory.store_pattern(out_state, 'exploration')
        return out_state, energy_adjustment

    def _enhance_resonance(self, state: np.ndarray) -> np.ndarray:
        enhanced = state.copy()
        enhanced[np.abs(state) > np.median(np.abs(state))] *= 1.15
        return enhanced / np.linalg.norm(enhanced)

    def _explore_quantum_space(self, state: np.ndarray) -> np.ndarray:
        noisy = state + np.random.normal(0, 0.01, size=state.shape)
        return noisy / np.linalg.norm(noisy)

    def measure(self) -> int:
        p = np.abs(self.state_vector) ** 2
        return int(np.random.choice(self.dimension, p=p / p.sum()))

    def get_entanglement_measure(self) -> float:
        p = np.abs(self.state_vector) ** 2
        p = p[p > 1e-12]
        return float(-np.sum(p * np.log2(p)))

    def coherence_norm(self) -> float:
        a = np.abs(self.state_vector)
        return float(max(0.0, a.sum() ** 2 - 1.0) / (self.dimension - 1))

    def get_state_metrics(self) -> Dict:
        return {
            'entropy': self.get_entanglement_measure(),
            'coherence': self.coherence_norm(),        # live value, not history
            'success_patterns': len(self.memory.success_patterns),
        }


# ==============================
# ASI Quantum Processor
# ==============================
class ASIQuantumProcessor(EnhancedQuantumProcessor):
    def __init__(self, n_qubits: int = 3):
        super().__init__(n_qubits)
        self.self_repair_system = SelfRepairSystem()
        self.problem_solver = ProblemSolver()
        self.goal_manager = GoalManager()
        # fix 3: SAME object — metrics read what stores write
        self.expanded_memory = self.memory
        self.current_energy = 50.0

    def apply_operation(self, operation_type: str):
        super().apply_operation(operation_type)
        system_state = {
            'energy': self.current_energy,
            'state_norm': float(np.linalg.norm(self.state_vector)),
        }
        self.self_repair_system.detect_faults(system_state)
        self.current_energy = system_state['energy']
        if system_state.get('reset_state'):
            self.reset_state()

    def expand_problem_solving(self, problem_type: str, data):
        return self.problem_solver.solve(problem_type, data)


# ==============================
# Modular Problem-Solving Framework
# (kept as your scaffold — these are stubs awaiting real implementations)
# ==============================
class ProblemSolver:
    def __init__(self):
        self.modules = {
            'pattern_recognition': self.pattern_recognition_module,
            'optimization': self.optimization_module,
            'prediction': self.prediction_module,
            'data_analysis': self.data_analysis_module,
            'natural_language_processing': self.nlp_module,
            'computer_vision': self.computer_vision_module,
            'external_influence': self.external_influence_module,
        }

    def solve(self, problem_type: str, data):
        if problem_type in self.modules:
            return self.modules[problem_type](data)
        logger.warning(f"Unknown problem type: {problem_type}")
        return None

    def pattern_recognition_module(self, _): return "Pattern recognized (stub)"
    def optimization_module(self, _):        return "Optimization complete (stub)"
    def prediction_module(self, _):          return "Prediction made (stub)"
    def data_analysis_module(self, _):       return "Data analyzed (stub)"
    def nlp_module(self, _):                 return "Text processed (stub)"
    def computer_vision_module(self, _):     return "Image processed (stub)"
    def external_influence_module(self, _):  return "Simulation-state transformation applied (stub)"


# ==============================
# Safety Monitor / Self-Optimizer (kept; honest stubs)
# ==============================
class SafetyMonitor:
    def check_compliance(self):
        logger.info("Compliance check (stub).")

    def emergency_shutdown(self):
        logger.info("Emergency shutdown (stub).")


class SelfOptimizer:
    def analyze_performance(self):
        logger.info("Performance analysis (stub).")

    def suggest_improvements(self):
        logger.info("Improvement suggestions (stub).")


# ==============================
# Direct Communication Interface
# ==============================
class DirectCommunicationInterface:
    @staticmethod
    def get_command() -> str:
        return input("Enter your optimization command: ").strip()

    @staticmethod
    def provide_feedback(message: str):
        print(f"[System Feedback]: {message}", flush=True)
        logger.info(f"Feedback provided: {message}")


# ==============================
# ASI Nature System
# ==============================
class ASINatureSystem:
    MAX_STEPS = 50
    ENERGY_DELTAS = [-0.5, 0.0, 0.5, 0.25, -0.25, 0.0]
    ENERGY_DECAY = 0.998        # per STEP — the agent must counteract it

    def __init__(self, n_qubits: int = 3):
        self.operations = ["superposition", "entangle", "phase", "swap",
                           "memory_recall", "external_influence"]
        self.quantum_processor = ASIQuantumProcessor(n_qubits)
        self.rl_agent = MetaReinforcementLearner(state_size=8,
                                                 action_size=len(self.operations))
        self.safety_monitor = SafetyMonitor()
        self.self_optimizer = SelfOptimizer()
        self.safety_metrics = {
            'energy_stability': 1.0, 'quantum_coherence': 1.0,
            'system_balance': 1.0, 'entanglement': 0.0,
            'memory_utilization': 0.0,
        }
        self.current_energy = 50.0
        self.step_count = 0
        self.consecutive_low_reward_episodes = 0
        self.low_reward_threshold = 0.3       # mean/step, unclipped (fix 6)
        # histories
        self.episode_rewards = []
        self.episode_lengths = []
        self.entanglement_levels = []
        self.balance_history = []
        self.coherence_history = []
        self.energy_history = []
        self.epsilon_history = []
        self.action_counts = Counter()

    # ---- environment core ---------------------------------------------------
    def reset(self) -> np.ndarray:
        """Fix 10: fresh episode — no cross-episode energy drift."""
        self.current_energy = 50.0
        self.step_count = 0
        self.quantum_processor.reset_state()
        self.quantum_processor.current_energy = self.current_energy
        self._update_safety_metrics(self.current_energy)
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """Deterministic observation — no random measure() sample (fix 10)."""
        p = np.abs(self.quantum_processor.state_vector) ** 2
        p = p / p.sum()
        max_entropy = np.log2(self.quantum_processor.dimension)
        return np.array([
            self.current_energy / 100.0,
            self.safety_metrics['energy_stability'],
            self.quantum_processor.get_entanglement_measure() / max_entropy,
            self.quantum_processor.coherence_norm(),
            float(p.max()),
            self.safety_metrics['system_balance'],
            self.quantum_processor.memory.utilization,
            self.step_count / self.MAX_STEPS,
        ], dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        if not (0 <= action < len(self.operations)):
            action = random.randint(0, len(self.operations) - 1)
        state_before = self.get_state()

        self.quantum_processor.apply_operation(self.operations[action])
        self.action_counts[self.operations[action]] += 1

        self.current_energy = self.current_energy * self.ENERGY_DECAY + self.ENERGY_DELTAS[action]
        self.current_energy = max(0.0, min(100.0, self.current_energy))
        self.quantum_processor.current_energy = self.current_energy
        self.step_count += 1

        self._update_safety_metrics(self.current_energy)

        # Goals: evaluate, then verify achievements against real metrics (fix 9)
        gm = self.quantum_processor.goal_manager
        gm.evaluate_performance(self.safety_metrics)
        achieved = gm.check_achievements(self.safety_metrics)

        extrinsic = self._calculate_reward(achieved)
        new_state = self.get_state()
        intrinsic = self.rl_agent.intrinsic_reward(state_before, new_state)  # fix 5
        reward = extrinsic + intrinsic                                       # fix 4: no clip

        hit_boundary = self.current_energy <= 0.0 or self.current_energy >= 100.0
        if hit_boundary:
            reward -= 1.0
        done = hit_boundary or self.step_count >= self.MAX_STEPS

        self.quantum_processor.expanded_memory.selective_store(
            self.quantum_processor.state_vector, reward,
            self.quantum_processor.get_state_metrics())
        return new_state, float(reward), done

    def _calculate_reward(self, goals_achieved: int = 0) -> float:
        """Convex combination in [0,1] + verified-goal bonus (fixes 4, 9)."""
        m = self.quantum_processor.get_state_metrics()
        max_entropy = np.log2(self.quantum_processor.dimension)
        energy_term = self.safety_metrics['energy_stability']
        quantum_term = 0.5 * (m['entropy'] / max_entropy) + 0.5 * m['coherence']
        balance_term = self.safety_metrics['system_balance']
        memory_term = self.safety_metrics['memory_utilization']
        reward = (0.45 * energy_term + 0.25 * quantum_term
                  + 0.20 * balance_term + 0.10 * memory_term)
        return reward + 0.05 * goals_achieved

    def _update_safety_metrics(self, energy: float):
        max_entropy = np.log2(self.quantum_processor.dimension)
        self.safety_metrics['energy_stability'] = max(0.0, 1.0 - abs(energy - 50.0) / 50.0)
        self.safety_metrics['quantum_coherence'] = self.quantum_processor.coherence_norm()
        self.safety_metrics['entanglement'] = self.quantum_processor.get_entanglement_measure() / max_entropy
        self.safety_metrics['memory_utilization'] = self.quantum_processor.memory.utilization
        self.safety_metrics['system_balance'] = float(np.mean([
            self.safety_metrics['energy_stability'],
            self.safety_metrics['quantum_coherence'],
            self.safety_metrics['entanglement'],
            self.safety_metrics['memory_utilization'],
        ]))

    def activate_adaptive_energy_boost(self):
        boost = min(15 + 10 * self.consecutive_low_reward_episodes, 50)
        self.current_energy = min(100.0, self.current_energy + boost)
        logger.info(f"Adaptive energy boost: +{boost} -> {self.current_energy:.2f}")

    # ---- training -----------------------------------------------------------
    def train(self, episodes: int = 1000, batch_size: int = 64,
              train_every: int = 4, random_policy: bool = False):
        mode = "BASELINE (random policy)" if random_policy else "learning"
        logger.info(f"Training ASI system v3 [{mode}]: {episodes} episodes")
        print(f"Training ASI system v3 [{mode}]...", flush=True)

        for episode in range(1, episodes + 1):
            state = self.reset()                       # fix 10
            total_reward = 0.0
            episode_entanglement = []

            for t in range(self.MAX_STEPS):
                action = self.rl_agent.act(state, force_random=random_policy)
                next_state, reward, done = self.step(action)
                self.rl_agent.remember(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                episode_entanglement.append(self.quantum_processor.get_entanglement_measure())
                if not random_policy and t % train_every == 0:
                    self.rl_agent.replay(batch_size)
                if done:
                    break

            # per-episode bookkeeping — LR adjusted exactly once (fix 7)
            if not random_policy:
                self.rl_agent.update_learning_rate(total_reward)

            mean_step_reward = total_reward / max(1, self.step_count)
            if mean_step_reward < self.low_reward_threshold:      # fix 6
                self.consecutive_low_reward_episodes += 1
                if self.consecutive_low_reward_episodes >= 5:
                    self.activate_adaptive_energy_boost()
                    self.consecutive_low_reward_episodes = 0
            else:
                self.consecutive_low_reward_episodes = 0

            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(self.step_count)
            self.entanglement_levels.append(float(np.mean(episode_entanglement)))
            self.balance_history.append(self.safety_metrics['system_balance'])
            self.coherence_history.append(self.safety_metrics['quantum_coherence'])
            self.energy_history.append(self.current_energy)
            self.epsilon_history.append(self.rl_agent.epsilon)

            if episode % 200 == 0:
                self.quantum_processor.expanded_memory.prune_patterns(threshold=10)

            if episode == 1 or episode % 10 == 0:
                print(f"Ep {episode:5d} | reward {total_reward:7.2f} "
                      f"| len {self.step_count:2d} | eps {self.rl_agent.epsilon:.3f} "
                      f"| energy {self.current_energy:5.1f} "
                      f"| coh {self.safety_metrics['quantum_coherence']:.3f} "
                      f"| balance {self.safety_metrics['system_balance']:.3f}", flush=True)

            # early stopping on plateau (kept from your design)
            if episode >= 400:
                recent = self.episode_rewards[-100:]
                prev = self.episode_rewards[-200:-100]
                if np.std(recent) < 0.05 and (np.mean(recent) - np.mean(prev)) < 0.01:
                    print("Early stopping: performance plateaued.", flush=True)
                    logger.info("Early stopping triggered.")
                    break

    # ---- interface / reporting ----------------------------------------------
    def process_command(self, command: str):
        command = command.lower()
        mapping = {
            "optimize neurotransmitter balance": ("superposition", "Applying superposition operation."),
            "increase mitochondrial efficiency": ("entangle", "Applying entanglement operation."),
            "reduce entropy": ("phase", "Applying phase operation."),
            "influence external reality": ("external_influence", "Applying random transformation to the SIMULATED state."),
        }
        for key, (op, msg) in mapping.items():
            if key in command:
                self.quantum_processor.apply_operation(op)
                DirectCommunicationInterface.provide_feedback(msg)
                return
        DirectCommunicationInterface.provide_feedback("Command not recognized.")

    def simulate_neural_input(self) -> str:
        return random.choice([
            "Optimize neurotransmitter balance",
            "Increase mitochondrial efficiency",
            "Reduce entropy",
            "Influence external reality",
        ])

    def display_dashboard(self):
        print("\n----- ASI System Dashboard -----")
        print(f"Energy: {self.current_energy:.3f}")
        for k, v in self.safety_metrics.items():
            print(f"{k.replace('_', ' ').title()}: {v:.3f}")
        print(f"RL Epsilon: {self.rl_agent.epsilon:.3f}")
        print("--------------------------------\n")

    def plot_metrics(self, path: str = "asi_v3_metrics.png"):
        fig, ax = plt.subplots(3, 2, figsize=(14, 12))
        r = np.array(self.episode_rewards)

        ax[0, 0].plot(r, alpha=0.35, label='reward')
        if len(r) >= 20:
            ma = np.convolve(r, np.ones(20) / 20, mode='valid')
            ax[0, 0].plot(np.arange(19, len(r)), ma, 'r-', lw=2, label='20-ep avg')
        ax[0, 0].set_title('Episode Reward'); ax[0, 0].legend()

        ax[0, 1].plot(self.energy_history, 'g-')
        ax[0, 1].axhline(50, color='gray', ls='--', lw=1)
        ax[0, 1].set_title('End-of-Episode Energy (target 50)')

        ax[1, 0].plot(self.coherence_history, 'm-')
        ax[1, 0].set_title('Quantum Coherence (l1, 0-1) — real values now')

        ax[1, 1].plot(self.balance_history, 'b-')
        ax[1, 1].set_title('System Balance')

        ax[2, 0].plot(self.epsilon_history, 'k-')
        ax[2, 0].set_title('Epsilon')

        if self.action_counts:
            ops, counts = zip(*self.action_counts.most_common())
            ax[2, 1].bar(ops, counts, color='orange')
            ax[2, 1].tick_params(axis='x', rotation=25)
        ax[2, 1].set_title('Action Usage (collapse check)')

        for a in ax.flat:
            a.grid(True, alpha=0.3)
        fig.suptitle('ASI Nature System v3', fontsize=14)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        print(f"Plot saved to {os.path.abspath(path)}", flush=True)
        plt.show()


# ==============================
# Main
# ==============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--baseline", action="store_true",
                        help="run with a random policy as a control experiment")
    parser.add_argument("--interactive", action="store_true",
                        help="prompt for a direct optimization command first")
    args = parser.parse_known_args()[0]

    print("\nInitializing ASI Nature System v3...")
    print("=" * 50)
    system = ASINatureSystem(n_qubits=3)

    if args.interactive:
        system.process_command(DirectCommunicationInterface.get_command())
    else:
        cmd = system.simulate_neural_input()
        print(f"Simulated Neural Command: {cmd}")
        system.process_command(cmd)

    system.display_dashboard()
    system.train(episodes=args.episodes, random_policy=args.baseline)
    system.display_dashboard()

    if not args.baseline:
        system.rl_agent.model.save("asi_v3_model.keras")
        print("Model saved to asi_v3_model.keras")

    r = system.episode_rewards
    print(f"\nMean reward first 50 episodes: {np.mean(r[:50]):.2f}")
    print(f"Mean reward last 50 episodes:  {np.mean(r[-50:]):.2f}")
    print(f"Goals achieved (lifetime): {len(system.quantum_processor.goal_manager.goal_history)}")

    system.plot_metrics()