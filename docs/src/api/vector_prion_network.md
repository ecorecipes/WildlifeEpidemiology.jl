# Vector-Borne, CWD Prion, Coinfection & Contact Networks

## Ross–Macdonald Vector-Borne Models

```@docs
RossMacdonaldModel
RossMacdonaldSimulation
ross_macdonald_at_temperature
vectorial_capacity
ross_macdonald_r0
ross_macdonald_ngm
ross_macdonald_rhs
simulate_ross_macdonald
```

## Chronic Wasting Disease (CWD) Environmental-Prion Model

```@docs
CWDPrionModel
CWDSimulation
cwd_dfe
cwd_ngm
cwd_rhs
simulate_cwd
```

## Two-Pathogen Coinfection Models

```@docs
CoinfectionModel
CoinfectionSimulation
coinfection_r0
coinfection_resident_equilibrium
coinfection_invasion_r0
coinfection_rhs
simulate_coinfection
```

## Contact-Network Epidemics (`Graphs.jl`)

```@docs
NetworkEpidemicModel
NetworkODESimulation
NetworkSSASimulation
network_epidemic_threshold
network_ode_rhs
simulate_network_ode
simulate_network_ssa
simulate_network_ssa_ensemble
```
