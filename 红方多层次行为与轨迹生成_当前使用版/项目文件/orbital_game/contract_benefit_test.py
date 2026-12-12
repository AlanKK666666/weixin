import math
import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from orbital_game.task_layer import AgentSpec,HVTSpec,TaskLayerConfig
from orbital_game.task_layer.contract_benefit import coalition_terms,individual_terms,expected_members
from orbital_game.task_layer.distributed_auction import run_distributed_preference_auction
from orbital_game.task_layer.fuel_time import TransferCandidate,TransferPlan


class ContractBenefitTests(unittest.TestCase):
    def test_transfer_cache_uses_exact_state_fuel_and_physics(self):
        from orbital_game.task_layer import contract_benefit as benefit
        real = benefit.evaluate_time_window
        with patch.object(benefit, "evaluate_time_window", wraps=real) as scan:
            for _ in range(2):
                coalition_terms(self.targets[0],["0"],self.agents,self.cfg)
            self.assertEqual(scan.call_count,1)
            self.agents["0"].position[0] += 1e-9
            coalition_terms(self.targets[0],["0"],self.agents,self.cfg)
            self.assertEqual(scan.call_count,2)
            self.agents["0"].fuel -= .01
            coalition_terms(self.targets[0],["0"],self.agents,self.cfg)
            self.assertEqual(scan.call_count,3)
            self.cfg.perturbation_model = "j2"
            coalition_terms(self.targets[0],["0"],self.agents,self.cfg)
            self.assertEqual(scan.call_count,4)

    def setUp(self):
        self.agents={str(i):AgentSpec(str(i),np.array([i*30.,0,0]),np.zeros(3),fuel=80) for i in range(3)}
        self.targets=[HVTSpec("A",np.zeros(3),np.zeros(3),value=100,resource_demand=2,damage_probability=.8),HVTSpec("B",np.array([100.,0,0]),np.zeros(3),value=80,resource_demand=1)]
        self.cfg=TaskLayerConfig(utility_model="contract_literal",max_dv=80,contract_k1=2,contract_k2=.1)

    def test_hand_calculated_original_equations(self):
        def scan(a,h,**kw):
            fuel=float(int(a.agent_id)+1)
            c=TransferCandidate(10,fuel,np.zeros((2,3)),0,0,True)
            return TransferPlan(fuel,10,np.zeros(3),1,candidates=[c])
        with patch("orbital_game.task_layer.contract_benefit.evaluate_time_window",scan):
            c=coalition_terms(self.targets[0],["0","1"],self.agents,self.cfg)
            self.assertAlmostEqual(c["value"],(100-(2*1+1)-(2*2+1))*.8)
            u=individual_terms("0",self.targets[0],{"0":"A","1":"A"},self.agents,self.cfg,self.targets)
            self.assertEqual(u["expected_members"],2)
            self.assertAlmostEqual(u["utility"],73.6/2*math.exp(-2/3)-3)
            self.assertEqual(expected_members(self.targets[0],self.targets[:1],self.agents),3)

    def test_real_auction_and_infeasible_transfer(self):
        r=run_distributed_preference_auction(list(self.agents.values()),self.targets,cfg=self.cfg,include_baselines=False)
        self.assertEqual(set(r.assignment),set(self.agents))
        self.assertTrue(all(np.isfinite(u) for u in r.individual_utilities.values()))
        far=replace(self.targets[0],position=np.array([1e8,0,0]))
        c=coalition_terms(far,["0"],self.agents,self.cfg)
        self.assertFalse(c["feasible"])
        self.assertLess(c["value"],0)

    def test_nonpositive_preference_is_not_certified_as_equilibrium(self):
        target=HVTSpec("low_value",np.zeros(3),np.zeros(3),value=0.0)
        result=run_distributed_preference_auction(
            [self.agents["0"]],[target],cfg=self.cfg,include_baselines=False
        )
        self.assertEqual(result.assignment,{"0":"low_value"})
        self.assertFalse(result.preference_feasible)
        self.assertFalse(result.global_converged)
        self.assertEqual(result.assignment_origin,"engineering_override")
        self.assertEqual(result.nonpositive_preference_agents,["0"])
        self.assertEqual(result.intervention_changes,1)

    def test_manager_hold_and_dynamic_target_use_original_utility(self):
        from orbital_game.task_layer.manager import TaskLayerManager
        manager=TaskLayerManager(cfg=self.cfg)
        manager.maybe_reallocate(None,list(self.agents.values()),self.targets)
        held=manager.maybe_reallocate(None,list(self.agents.values()),self.targets)
        self.assertEqual(set(held.assignment),set(self.agents))
        extra=HVTSpec("new",np.array([50.,0,0]),np.zeros(3),value=1000)
        added=manager.maybe_reallocate(None,list(self.agents.values()),self.targets+[extra])
        self.assertIn("new",added.assignment.values())


if __name__=="__main__":unittest.main()
