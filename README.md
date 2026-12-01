# AGAMA initial conditions for isolated disc galaxies

Scripts for building equilibrium initial conditions (stellar disc + live dark-matter halo,
optionally a gas disc) with [AGAMA](https://github.com/GalacticDynamics-Oxford/AGAMA)
(Vasiliev 2019, MNRAS 482, 1525), and writing them as Gadget HDF5 files.

## Pipeline

```
make_AGAMA_ini.py    ->  ini/AGAMA_C<C>_MD<MD>_Q<Q>.ini   model parameters (grid in C = Rh/Rd, MD = Mdisk/Mhalo; target Q at Rd)
run_AGAMA_model.py   ->  model_{stars,dm[,gas]}_final_<tag>.txt  + model_final_<tag>.hdf5 (--hdf5)
check_gadget_run.py      stability diagnostics of a Gadget-4 run (halo/disc radii, thickness, dispersions, A2, energy)
plot_projection_grid.py  face-on / edge-on projections of every snapshot (--ptype 0 for gas)
check_subhalos.py        track subhalo orbits and mass loss (PartType3) through a Gadget-4 run
plot_substructure_evolution.py  face-on/edge-on projections per snapshot of disc, smooth halo and subhaloes
check_ringing.py         look for ringing (vertical breathing, radial oscillations) in stellar/gas discs of a high-cadence run
```

* **Disc:** `QuasiIsothermal` DF; **halo:** isotropic `QuasiSpherical` DF reproducing a Hernquist profile.
  Both are iterated to self-consistency in the total potential. The disc is specified by a target
  Toomre Q at R = Rd plus either an exponential scale height h_z/Rd (default: Q = 2, h_z = 0.1 Rd;
  sigma_z/sigma_R is then an output) or a constant sigma_z/sigma_R (`hz_Rd=None`; the thickness is
  then an output). Both dispersions decline as exp(-R/2Rd) (`sigmaz0`/`Rsigmaz` rather than `Hdisk`).
  `run_AGAMA_model.py` rescales sigmar0 (for Q) and sigmaz0 (for h_z) until the self-consistent model
  meets the targets (`[Calibration]` section; disable with `--no-calibrate`) and suggests a disc
  softening ~z0/4.
* **Gas (optional, `gas_disc.py`):** isothermal exponential disc in vertical hydrostatic equilibrium,
  included in the self-consistent potential; `u = c_s^2` for Gadget-4 `ISOTHERM_EQS`.
* **DM substructure (optional, `substructure.py`):** a fraction `--sub-frac` of the halo mass in
  bound, tidally truncated NFW subhaloes (dN/dm ~ m^-1.9, anti-biased radial distribution, orbits from
  an equilibrium DF). The smooth halo is reduced by the mean subhalo density, so the mean potential is
  unchanged. Subhalo particles are PartType3 (same particle mass as the halo), not mirrored; a
  catalogue `model_subhalos_<tag>.txt` lists each subhalo's properties and ParticleID range.
* **Quiet start (optional, `--quiet-start`, `quietstart.py`):** every component (disc, halo, gas,
  each subhalo) is sampled the same way: a weighted quasi-random pool from AGAMA (`method=1`) is
  ordered along a 3D Hilbert curve in rank-transformed action space (J_R, J_z, J_phi) and
  systematically resampled to equal-mass particles, which are then point-mirrored. This removes
  most of the Poisson noise in the action distribution and in M(<r) (e.g. halo M(<r) error
  ~0.3-2% instead of ~2-9% for 1e5 particles).
* **Triaxial / tilted halo (optional, `--halo-p/--halo-q/--halo-tilt ...`, `tilted_halo.py`):** Dehnen
  profile on ellipsoids m^2 = (pq)^(2/3) (X^2 + Y^2/p^2 + Z^2/q^2) (so M(<m) is the spherical M(r)),
  tilted by `--halo-tilt` degrees out of the disc plane (default: the major axis rises out of the
  plane, as in Han et al. 2022). Shape and tilt can change from inner to outer values across
  `--halo-r-tilt` (e.g. a tilted triaxial inner halo inside a spherical outer one). The disc DF is
  made self-consistent in the azimuthally averaged halo, so the halo's non-axisymmetric forcing
  (printed as Q_T(R) and max|F_z|/F_R in the midplane) acts on the disc from t = 0. The halo is a
  Schwarzschild orbit-superposition model in the full potential: density constrained on a radial
  grid x real spherical harmonics (even l <= `--sch-lmax`, all m; AGAMA's own Targets need triaxial
  symmetry), isotropy (`--sch-beta`) and regularisation (`--sch-reg`), weights solved with scipy
  L-BFGS-B (AGAMA's `solveOpt` needs CVXOPT/GLPK, which this install lacks). Halo particles are taken
  at evenly spaced times along each orbit and are always point-mirrored. `--halo-check` integrates a
  subsample for 2 Gyr in the fixed potential and reports M(<r) and shape/tilt vs time. The orbit
  library is saved as `model_<tag>_halo_orbits.npz` and the full potential as
  `model_<tag>_potential_full.ini`. `--halo-schw` builds a spherical control the same way.
  With `--sub-frac`, the subhaloes follow the host's shape and tilt (rho_sub(x) = f(m) rho_host(x),
  the anti-biased f above at the host's ellipsoidal radius m): the smooth halo and the subhalo centres are two weight sets fitted
  on the same orbit library (centres drawn at random times along their orbits, not mirrored), so the
  mean potential is exactly the triaxial host's. Subhalo weights are saved as `weights_sub` in the npz.
  `--halo-spin f` makes the halo stream about a spin axis (default the inner halo's major axis;
  `--halo-spin-axis`, or `--halo-spin-theta/--halo-spin-phi` for any direction): each orbit whose
  time-averaged angular momentum points against the axis is time-reversed with probability f
  (f < 0 spins about -axis). Reversing a whole orbit keeps its time-averaged density, so the
  equilibrium is exact (flipping single particles would not be in a triaxial halo, where L along an
  axis is not conserved on box orbits). Only tube orbits about the axis carry net spin, so the
  maximum (f = 1) depends on the shape. `--halo-spin-lambda L` instead reverses orbits (in random order) until
  lambda' within r200 equals L exactly (e.g. 0.035, the cosmological median). The log reports lambda' (Bullock et al. 2001) within r200;
  `--halo-check` also follows j_n(<r) for 2 Gyr. Not combinable with `--sub-frac`.
* HDF5 output is point-symmetrically mirrored (`write_mirror_particles.py`); masses default to Msun,
  matching gadget4 `UnitMass_in_g = 1.988e33`.

## Example

```bash
cd ini && python ../make_AGAMA_ini.py && cd ..
python run_AGAMA_model.py ini/AGAMA_C7p5_MD0p02_Q1p2.ini --ndisk 1e6 --nhalo 1e7 --hdf5
python run_AGAMA_model.py ini/AGAMA_C7p5_MD0p02_Q1p2.ini --gas-frac 0.1 --gas-cs 10 --ngas 1e6 --hdf5 --tag gas0p1
python run_AGAMA_model.py ini/AGAMA_C7p5_MD0p02_Q1p2.ini --sub-frac 0.05 --nhalo 1e7 --hdf5 --tag sub0p05
python run_AGAMA_model.py ini/AGAMA_C7p5_MD0p02_Q1p2.ini --quiet-start --ndisk 1e6 --nhalo 1e7 --hdf5 --tag qs
python run_AGAMA_model.py ini/AGAMA_C10p0_MD0p01.ini --quiet-start --halo-p 0.75 --halo-q 0.7 --halo-tilt 25 --hdf5 --tag tilt25
python run_AGAMA_model.py ini/AGAMA_C10p0_MD0p01.ini --quiet-start --halo-p 0.75 --halo-q 0.7 --halo-tilt 25 \
    --halo-r-tilt 15 --halo-p-out 1 --halo-q-out 1 --hdf5 --tag tilt25in   # only the inner halo tilted
python run_AGAMA_model.py ini/AGAMA_C10p0_MD0p01.ini --quiet-start --halo-p 0.9 --halo-q 0.65 \
    --sub-frac 0.05 --nhalo 1e7 --hdf5 --tag tri_sub0p05   # triaxial halo with substructure
python run_AGAMA_model.py ini/AGAMA_C10p0_MD0p01.ini --quiet-start --halo-p 0.75 --halo-q 0.7 --halo-tilt 25 \
    --halo-spin 0.5 --hdf5 --tag tilt25_spin0p5   # tilted halo streaming about its major axis
python run_AGAMA_model.py ini/AGAMA_C10p0_MD0p01.ini --quiet-start --halo-schw --hdf5 --tag sphschw   # spherical control
```

For Gadget-4 runs with substructure, set `SofteningClassOfPartType3` to the halo softening class.

## Installing AGAMA (macOS, Homebrew)

```bash
brew install gsl
CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib \
  pip install --no-build-isolation agama --config-settings --build-option=--yes
```

Notes for AGAMA 1.0: `outerCutoffRadius` is not accepted for `type=Dehnen` (dropped by default;
`--halo-cutoff` applies it via a truncated `Spheroid`).
