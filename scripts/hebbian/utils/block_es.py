"""OpenAI-ES that updates the learning rule more often than the start weights (Fuda, Dec 12).

The Hebbian genome is [W | A | B | C | D]: W = the start weights (n_w values), then the four rule blocks.
With the plain OpenAI-ES, evolution can raise the fitness through W alone and leave the rule unused
("adaptation collapse": the controller behaves like a static network). Here the generations alternate:

    rule generation:  only A, B, C, D are perturbed and updated; W is the same in the whole population
    W generation:     joint=True (default):  the whole genome is perturbed and updated (W and the rule together)
                      joint=False: only W is perturbed and updated; the rule is the same in the whole population

in the pattern  rule_gens : w_gens  (e.g. 3 : 1 -> rule, rule, rule, W, rule, ...). With joint=True and 3 : 1 the
rule is updated in every generation and W in every 4th: 4 rule updates for 1 W update.
Because only one block differs inside a generation, the fitness ranking of that generation says how to
change that block only, and the improvement has to come mostly from the rule.

Everything else is as in OpenAIES (mirrored pairs, centred ranks, Adam or sgd, weight decay, cosine lr).
Adam keeps its running averages per parameter and counts the updates of each block separately, so a block
that is waiting does not move and does not lose its averages.
"""
import copy

import numpy as np

from .EA import OpenAIES


class BlockOpenAIES(OpenAIES):
    def __init__(self, params, output_dir="./results"):
        self.n_w = int(params["n_w"])                                # size of the W block
        self.rule_gens, self.w_gens = (int(v) for v in params["block_updates"])
        self.joint = bool(params.get("block_joint", True))          # W generations update the rule too
        if self.rule_gens < 1 or self.w_gens < 1:
            raise ValueError("block_updates needs at least 1 generation for each block, e.g. 4 1")
        if not 0 < self.n_w < params["D"]:
            raise ValueError("block updates need a genome with start weights and rules (--genome w_abcd)")
        super().__init__(params, output_dir)                         # calls _ask() for generation 0
        self.t_param = np.zeros(self.D)                              # Adam updates done, per parameter

    def block_of(self, gen):
        """'rule' or 'w': the block perturbed and updated in generation gen."""
        return "rule" if gen % (self.rule_gens + self.w_gens) < self.rule_gens else "w"

    def _ask(self):
        self.block = self.block_of(self.gen)                         # block of the population created now
        self.active = np.zeros(self.D, dtype=bool)
        if self.block == "rule":
            self.active[self.n_w:] = True
        elif self.joint:
            self.active[:] = True
        else:
            self.active[:self.n_w] = True
        half = np.zeros((self.Np // 2, self.D))
        half[:, self.active] = np.random.randn(self.Np // 2, int(self.active.sum()))
        self.eps = np.concatenate([half, -half])                     # mirrored noise, 0 on the waiting block
        return self.theta + self.sigma * self.eps

    def get_new_genome(self):
        # keep track of the best genome seen so far (f_new: lower is better)
        pop_best = np.min(self.f_new)
        if self.f_best_so_far == [] or pop_best < self.f_best_so_far[-1]:
            self.f_best_so_far.append(pop_best)
            self.x_best_so_far.append(copy.deepcopy(self.x_new[np.argmin(self.f_new), :].squeeze()))
        else:
            self.f_best_so_far.append(self.f_best_so_far[-1])
            self.x_best_so_far.append(self.x_best_so_far[-1])

        a = self.active                                              # the block this population explored
        ranks = self._centered_ranks(-np.asarray(self.f_new))
        grad = ranks @ self.eps[:, a] / (self.Np * self.sigma)
        grad -= self.weight_decay * self.theta[a]

        if self.lr_schedule == "cosine":
            frac = min(self.gen / self.lr_total_gens, 1.0)
            self.lr = self.lr_min + 0.5 * (self.lr0 - self.lr_min) * (1 + np.cos(np.pi * frac))
        self.gen += 1
        if self.es_optimizer == "sgd":
            step = self.lr * grad
        else:                                                        # Adam, only on the active block
            self.t_param[a] += 1
            self.m[a] = self.beta1 * self.m[a] + (1 - self.beta1) * grad
            self.v[a] = self.beta2 * self.v[a] + (1 - self.beta2) * grad ** 2
            m_hat = self.m[a] / (1 - self.beta1 ** self.t_param[a])
            v_hat = self.v[a] / (1 - self.beta2 ** self.t_param[a])
            step = self.lr * m_hat / (np.sqrt(v_hat) + self.adam_eps)
        self.theta[a] = self.theta[a] + step
        self.last_step_norm = float(np.linalg.norm(step))
        self.last_block = self.block                                 # block updated just now (for the log)

        self.x = copy.deepcopy(self.x_new)
        self.f = copy.deepcopy(self.f_new)
        self.x_new = self._ask()
        return self.x_new