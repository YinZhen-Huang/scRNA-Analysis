# Agent package installation status, 2026-05-05

This file is the short operational note for Huang YinZhen's local omics Agent.

## Completed

- `nature-skills` was cloned to `D:\14090\agent_packages\nature-skills`.
- The Agent now has an internal package registry at `scrna_studio.agent_package_registry`.
- The training page now shows the package registry, local paths, call policy, and authorization status.
- The Agent decision plan now includes `nature-skills/nature-figure` as a publication-figure quality layer for RNA, proteomics, and imaging workflows.
- CellProfiler official Windows installer was already downloaded to `D:\14090\TEMPOmap_official_data\tools\CellProfiler-Windows-4.2.8.exe`.
- A D-drive conda environment was created at `D:\14090\conda_envs\cellprofiler-4.2.8` to avoid using C-drive space.
- The CellProfiler 4.2.8 wheel was downloaded to `D:\14090\agent_packages\python_wheels\cellprofiler\cellprofiler-4.2.8-py3-none-any.whl`.

## Not fully completed

- CellProfiler silent installer returned `ExitCode=2` and did not install files into `D:\14090\CellProfiler-4.2.8`. This usually means the installer needs an interactive GUI/admin confirmation.
- `pip install cellprofiler==4.2.8` inside the D-drive Python 3.8 environment did not complete because the dependency `python-javabridge` has no matching Windows wheel in the tested resolution path.
- MATLAB was not installed because full MATLAB requires a MathWorks account and a valid license. The intended D-drive installation target is `D:\14090\MATLAB`.

## Practical next step

- For CellProfiler: run the downloaded installer manually and choose `D:\14090\CellProfiler-4.2.8` as the install directory if the installer allows it.
- For MATLAB: sign in with a licensed MathWorks account, choose custom install, and set the install directory to `D:\14090\MATLAB`.
- After either installation succeeds, update `scrna_studio/agent_package_registry.py` from `installer_downloaded_gui_install_needed` or `license_login_required` to `installed`.
