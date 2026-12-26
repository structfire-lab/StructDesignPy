# Reading shell values

Pass the displacement components of the same [element](flat_shell.md) in corner order to shell_response. Positions are global. Components of the resultants use the local axes. Retain each point and its basis when comparing meshes. The four natural sample points follow corner order scaled by 1/√3.

With a linear through-thickness stress profile, integration of stress gives membrane force N (N/m). Integrating stress times signed depth gives moment M (N·m/m). For thickness t in m the two face stresses are N/t ± 6M/t² in Pa, with the plus sign on the positive face. Positive normal moment increases tension there. The transverse shear outputs are integrated forces per length. The drilling penalty is excluded. No interface contact stress is recovered.
