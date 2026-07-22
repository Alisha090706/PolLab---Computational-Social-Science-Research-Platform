# simulation/engine.py
# Algorithm 1 from paper — Social Network Simulation

import numpy as np
import uuid
import time
from config import Config
from agents.agent import reaction_probability
from agents.behavior_controller import BehaviorController
from agents.llm_service import generate_post, generate_comment, assess_message_opinion
from network.recommender import RecommendationSystem


class SimulationEngine:
    """
    Implements Algorithm 1:
    1. Initialize agents + network
    2. For each iteration:
       a. Content generation: agents post with probability Ppost
       b. Recommendation: each agent gets N messages
       c. Interaction: each agent reacts with P_react
       d. Network update: follow/unfollow
    """

    def __init__(self, agents, social_network, condition='polarized'):
        self.agents      = agents
        self.network     = social_network
        self.condition   = condition
        self.recommender = RecommendationSystem(social_network)
        self.all_messages = []   # M — global message pool
        self.iteration    = 0

        self.stats = {
            'total_posts': 0, 'total_likes': 0,
            'total_comments': 0, 'total_reposts': 0,
            'posts_per_iter': [], 'interactions_per_iter': [],
            # ENHANCED LAYER 4 (behavior controller): tracks how many
            # interaction decisions went through each path, useful for
            # verifying the routing is working and for the comparison
            # writeup (baseline loop vs controller-driven decisions)
            'decisions_via_baseline_loop': 0,
            'decisions_via_controller': 0,
            'controller_action_counts': {'like': 0, 'comment': 0, 'repost': 0, 'ignore': 0},
        }

    def run(self, n_iterations=None):
        """Main simulation loop — Algorithm 1 lines 4-17"""
        if n_iterations is None:
            n_iterations = Config.N_ITERATIONS

        print(f"\nSimulation: {n_iterations} iterations, {len(self.agents)} agents, condition={self.condition}")

        for t in range(1, n_iterations + 1):
            self.iteration = t
            print(f"\n  Iteration {t}/{n_iterations}")
            self._run_iteration()

        print(f"\nSimulation complete.")
        print(f"  Posts: {self.stats['total_posts']}")
        print(f"  Likes: {self.stats['total_likes']}")
        print(f"  Comments: {self.stats['total_comments']}")
        print(f"  Reposts: {self.stats['total_reposts']}")
        return self.all_messages

    def step(self, iteration=None):
        """Public single-step API: run exactly one iteration.

        Lets callers (e.g. researcher_routes.py) drive the loop
        externally, one iteration at a time, instead of using run().
        """
        if iteration is not None:
            self.iteration = iteration
        else:
            self.iteration += 1
        self._run_iteration()

    def _run_iteration(self):
        # ── Content generation phase (lines 6-12) ─────────────────
        new_msgs = []
        for agent in self.agents:
            if agent.should_post():
                msg = self._create_message(agent)
                if msg:
                    new_msgs.append(msg)
                    agent.add_to_history({
                        'action': 'posted',
                        'author': agent.username,
                        'content': msg['content'][:70]
                    })

        self.all_messages.extend(new_msgs)
        self.stats['total_posts'] += len(new_msgs)
        self.stats['posts_per_iter'].append(len(new_msgs))
        print(f"    Generated {len(new_msgs)} posts")

        # ── Interaction phase (lines 13-17) ───────────────────────
        n_interactions = 0
        for agent in self.agents:
            # Equation 20: recommend top N by influence score
            recommended = self.recommender.recommend_for_agent(
                agent, self.all_messages
            )
            for msg in recommended:
                agent.seen_messages.add(msg['id'])
                interactions = self._model_interactions(agent, msg)
                n_interactions += len(interactions)
                for itype in interactions:
                    agent.add_to_history({
                        'action': itype,
                        'author': msg['author_username'],
                        'content': msg['content'][:70]
                    })
            # Dynamic network update
            self.network.update_network(agent)

        self.stats['interactions_per_iter'].append(n_interactions)
        print(f"    Interactions: {n_interactions}")

    def _create_message(self, agent):
        content = generate_post(agent)
        if not content:
            return None
        return {
            'id':                  str(uuid.uuid4()),
            'author_id':           agent.id,
            'author_username':     agent.username,
            'author_opinion':      agent.opinion,
            'author_stance':       agent.stance,
            'author_is_influencer': agent.is_influencer,
            'content':             content,
            'timestamp':           time.time(),
            'iteration':           self.iteration,
            'likes':               0,
            'comments':            0,
            'reposts':             0,
            'comment_list':        [],
        }

    def _model_interactions(self, agent, message):
        """
        Dispatcher between two interaction decision paths:

        BASELINE PATH (_model_interactions_baseline): the original paper's
        approach — independently roll a probability for each interaction
        type (like, comment, repost). Can result in 0, 1, 2, or 3
        simultaneous actions on one post. Used for ALL agents when
        config.USE_BEHAVIOR_CONTROLLER=False, and ALWAYS used for agents
        with no enhanced layers active (personality_profile and
        memory_store both None) regardless of the config flag — a
        baseline agent has nothing for the controller to score with.

        CONTROLLER PATH (_model_interactions_controller): Layer 4 of the
        enhanced architecture — scores all 4 possible actions (including
        ignore) using personality + memory + emotion, picks exactly one.
        Only used when config.USE_BEHAVIOR_CONTROLLER=True AND the agent
        has at least one enhanced layer active.
        """
        use_controller = Config.USE_BEHAVIOR_CONTROLLER and agent.is_enhanced

        if use_controller:
            self.stats['decisions_via_controller'] += 1
            return self._model_interactions_controller(agent, message)
        else:
            self.stats['decisions_via_baseline_loop'] += 1
            return self._model_interactions_baseline(agent, message)

    def _model_interactions_baseline(self, agent, message):
        """
        Equation 7: P_react for each interaction type.
        LLM assesses message opinion (eq 8), then computes reaction probability.
        This is the ORIGINAL decision path — unchanged from the paper's
        Algorithm 1, even when personality/memory/emotion/bias modifiers are
        present (they scale individual probabilities but the underlying
        independent-roll structure is the same as equation 7).
        """
        # Equation 8: pi(Ai, m) — cached per message
        pi_val = assess_message_opinion(message['id'], message['content'])
        oi = agent.opinion
        interactions = []

        # ENHANCED LAYER 3: emotion state toward this specific author.
        # None for baseline agents (no memory_store) — reaction_probability
        # treats None as "use baseline behavior, no change".
        emotion_state = agent.get_emotion_state(message['author_id'])

        # ENHANCED LAYER 3b: cognitive bias importance weight for this message.
        # None for baseline agents (no bias_profile) — reaction_probability
        # treats None as "use baseline behavior, no change".
        bias_weight = None
        if agent.bias_profile is not None:
            from agents.cognitive_bias import detect_hostile_tone
            bias_weight = agent.bias_profile.compute_importance_weight(
                agent_opinion=oi,
                message_opinion=pi_val,
                author_opinion=message.get('author_opinion', pi_val),
                is_hostile_tone=detect_hostile_tone(message.get('content', ''))
            )

        for itype in ['like', 'comment', 'repost']:
            p = reaction_probability(
                oi, pi_val, itype,
                personality=agent.personality_profile,
                emotion_state=emotion_state,
                bias_weight=bias_weight
            )
            if np.random.random() < p:
                interactions.append(itype)
                self._apply_interaction(agent, message, itype, pi_val)

        return interactions

    def _model_interactions_controller(self, agent, message):
        """
        ENHANCED LAYER 4 (behavior controller): scores like/comment/repost/
        ignore as a single decision and selects exactly one action.
        This is the architectural shift described in the research proposal —
        behavior is decided FIRST, then (if the decision wasn't 'ignore')
        the LLM is called to generate the appropriate text for that one
        action, rather than the LLM being called multiple times for
        independently-rolled actions.
        """
        pi_val = assess_message_opinion(message['id'], message['content'])
        controller = BehaviorController(agent)
        action, scores = controller.decide_action(message, pi_val)

        self.stats['controller_action_counts'][action] += 1

        if action == 'ignore':
            return []  # no action taken — but still "decided", not just skipped

        self._apply_interaction(agent, message, action, pi_val)
        return [action]

    def _apply_interaction(self, agent, message, itype, pi_val):
        # ENHANCED LAYER 2 (memory module): determine agreement direction
        # once, used both for memory recording and comment generation.
        # No-op cost for baseline agents since remember_interaction()
        # checks memory_store is not None internally.
        agree = (pi_val * agent.opinion) >= 0

        if itype == 'like':
            message['likes'] += 1
            self.stats['total_likes'] += 1
            agent.remember_interaction(
                message['author_id'], message['author_username'],
                'liked', agree, message['content']
            )

        elif itype == 'repost':
            message['reposts'] += 1
            self.stats['total_reposts'] += 1
            agent.remember_interaction(
                message['author_id'], message['author_username'],
                'reposted', agree, message['content']
            )

        elif itype == 'comment':
            message['comments'] += 1
            self.stats['total_comments'] += 1
            text = generate_comment(
                agent, message['content'], message['author_username'],
                agree, original_author_id=message['author_id']
            )
            agent.remember_interaction(
                message['author_id'], message['author_username'],
                'commented', agree, message['content']
            )
            if text:
                message['comment_list'].append({
                    'id':              str(uuid.uuid4()),
                    'author_id':       agent.id,
                    'author_username': agent.username,
                    'content':         text,
                    'timestamp':       time.time(),
                    'likes':           0,
                })

    def get_simulation_state(self):
        """Full serializable state for saving to database"""
        return {
            'condition':     self.condition,
            'iteration':     self.iteration,
            'messages':      self.all_messages,
            'stats':         self.stats,
            'network_stats': self.network.get_network_stats(),
            'agents':        [a.to_dict() for a in self.agents],
        }
