# Architecture

The intended package boundaries are:

- `src/ams_gfn/gflownet/`: environments, transitions, policies, and sampling;
- `src/ams_gfn/active_learning/`: surrogate models, acquisition functions, and
  query loops;
- `src/ams_gfn/models/`: reusable model definitions;
- `src/ams_gfn/objectives/`: rewards and constraints;
- `configs/`: Hydra configuration;
- `tests/`: unit and integration tests.

Keep experiment entry points thin and place reusable behavior in the package.
