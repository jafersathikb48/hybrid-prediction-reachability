"""Published methods, rebuilt on the same driving task to compare against.

===================  ==========================================  ======================
``cls_td3``          TD3 that sees predicted trajectories        ``networks``, ``td3``
``mpc_ppo``          PPO that sets the speed an MPC drives at    ``mpc``
``td3_zonotope``     TD3 behind a reachable-zonotope shield      ``zonotopes``, ``td3``
``conformal_mpc``    MPC kept clear of conformal prediction      ``networks``, ``conformal``
                     regions, without learning to drive
===================  ==========================================  ======================

Plain PPO needs no code of its own. ``env`` puts the parts into the driving task; how each
method follows its paper, and where it had to differ, is in ``docs/modules/comparison.md``.
"""
