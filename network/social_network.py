# network/social_network.py
# Social network model — equations 14-18 from paper

import numpy as np
from config import Config
from agents.agent import rho


class SocialNetwork:
    """
    Directed graph G = (V, E) where edges = follow relationships.
    Equations 14-16: G=(V,E), V={A1..An}, E⊆{(Ai,Aj)|i≠j}
    """

    def __init__(self, agents):
        self.agents    = agents
        self.agent_map = {a.id: a for a in agents}
        # edges[follower_id] = set of followed agent IDs
        self.edges = {a.id: set() for a in agents}

    def initialize_network(self):
        """
        Equation 17: Probabilistic initial connections based on opinion
        homophily and influencer status.
        pi > ps > pd
        """
        pi = Config.P_FOLLOW_INFLUENCER   # same side + influencer
        ps = Config.P_FOLLOW_SAME          # same opinion sign, not influencer
        pd = Config.P_FOLLOW_DIFF          # different opinion sign

        for ai in self.agents:
            for aj in self.agents:
                if ai.id == aj.id:
                    continue
                same_sign = (np.sign(ai.opinion) == np.sign(aj.opinion))
                if same_sign and aj.is_influencer:
                    p = pi
                elif same_sign:
                    p = ps
                else:
                    p = pd
                if np.random.random() < p:
                    self.edges[ai.id].add(aj.id)

        self._sync_follower_sets()
        stats = self.get_network_stats()
        print(f"  Network initialized: {stats['total_edges']} follow relationships, "
              f"avg followers={stats['avg_followers']:.1f}")

    def _sync_follower_sets(self):
        """Keep agent.followers and agent.following in sync with edge dict"""
        for a in self.agents:
            a.following = set(self.edges[a.id])
            a.followers = set()
        for follower_id, followed_set in self.edges.items():
            for fid in followed_set:
                if fid in self.agent_map:
                    self.agent_map[fid].followers.add(follower_id)

    def update_network(self, agent):
        """
        Connection dynamics per time step.
        Following: uses reaction probability with agent opinions directly (w=0, c=0).
        Unfollowing: random with probability P_UNFOLLOW.
        """
        # Unfollow — random dissolution
        to_drop = [fid for fid in list(self.edges[agent.id])
                   if np.random.random() < Config.P_UNFOLLOW]
        for fid in to_drop:
            self.edges[agent.id].discard(fid)

        # Follow — opinion-based (w=0 so opinion strength doesn't matter, just alignment)
        params = Config.REACTION_PARAMS['follow']
        for other in self.agents:
            if other.id == agent.id or other.id in self.edges[agent.id]:
                continue
            # With w=0: P_follow = pb * rho(oi, oj, c=0)
            rho_val = rho(agent.opinion, other.opinion, params['c'])
            p_follow = params['pb'] * rho_val
            if np.random.random() < p_follow:
                self.edges[agent.id].add(other.id)

        self._sync_follower_sets()

    def get_influence_score(self, agent):
        """Equation 18: eta(Aj) = |followers(Aj)| / (|V| - 1)"""
        n = len(self.agents)
        if n <= 1:
            return 0.0
        return len(agent.followers) / (n - 1)

    def get_network_stats(self):
        scores = [self.get_influence_score(a) for a in self.agents]
        return {
            'total_edges':   sum(len(v) for v in self.edges.values()),
            'avg_followers': float(np.mean([len(a.followers) for a in self.agents])),
            'avg_following': float(np.mean([len(a.following) for a in self.agents])),
            'max_influence': float(max(scores)) if scores else 0.0,
        }
