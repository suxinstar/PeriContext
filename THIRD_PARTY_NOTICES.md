# Third-party notices

## HyperD

The traffic forecasting implementation is derived from **HyperD: Hybrid Periodicity Decoupling Framework for Traffic Forecasting**, by Minlan Shao, Zijian Zhang, Yili Wang, Yiwei Dai, Xu Shen, and Xin Wang.

Upstream source: https://github.com/ll121202/HyperD

The PeriContext implementation adds cross-period reference construction, residual-conditioned periodic calibration, the associated experimental configurations, and supporting research modules. Original class names are retained for checkpoint compatibility. Model modules and experiment configurations are published under the `baseline/` directory.

The inspected upstream HyperD repository did not supply an explicit repository license. This release makes no claim to relicense upstream HyperD code. Reuse of upstream components remains subject to the permissions of their respective rights holders.

## BasicTS

The bundled `basicts/` directory is based on **BasicTS**, whose local version identifier is `0.4.6.2`. It includes the project-specific integration of auxiliary losses in the forecasting runner. It is a project snapshot rather than a new upstream BasicTS release.

Upstream source: https://github.com/GestaltCogTeam/BasicTS

BasicTS is distributed under the Apache License, Version 2.0. A copy of its upstream license is included at [LICENSES/BasicTS-Apache-2.0.txt](LICENSES/BasicTS-Apache-2.0.txt). The license text was retrieved from the upstream 0.4.x-era source at commit `f606324c70e832af31d34a06b9ca09d25ef849c4`.

## Dependencies and datasets

EasyTorch, PyTorch, NumPy, SciPy, and the other installed dependencies retain their own licenses. They are installed separately from `requirements.txt`.

The PEMS benchmark data and graph files are obtained separately through the upstream dataset distribution. This repository includes only the dataset description metadata and does not grant additional rights to the data.

## Scope of this release

This repository publishes a source snapshot for the PeriContext manuscript. It does not grant a new blanket license over the combined project or override third-party terms.
