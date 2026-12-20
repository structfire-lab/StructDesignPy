"""Detached one-level rigid-link reactions at an existing accepted spatial pose."""


def describe_rigid_reactions(model, state, raw, retained_net):
    """Return actions of each link on its nodes, not member end forces.

    R = internal - applied. At a slave, the link supplies R_s; at its
    master it supplies -J.T R_s. Support reactions are the retained fixed
    components of P.T R, including transferred slave actions.
    """
    links = []
    for binding in model._bindings:
        master, slave = binding.master, binding.slave
        kinematics = binding.link.kinematics(state.poses[master])
        if kinematics.slave_pose != state.poses[slave]:
            raise ValueError('accepted rigid slave pose mismatch')
        indices = model._spatial_rows[slave]
        slave_action = raw[indices]
        master_action = -(kinematics.jacobian.T @ slave_action)
        links.append(dict(
            master=model.dofs.node_ids[master], slave=model.dofs.node_ids[slave],
            reference_offset_m=list(binding.link.reference_offset_m),
            current_offset_m=list(kinematics.current_offset_m),
            slave_constraint_action=slave_action.tolist(),
            master_constraint_action=master_action.tolist(),
        ))
    return dict(
        schema='fireexchange.spatial-rigid-equilibrium/0.1',
        retained_indices=list(model._retained),
        retained_net=retained_net.tolist(),
        rigid_links=links,
        support_reactions=[dict(index=model._retained[i], value=float(retained_net[i]))
                           for i in model._fixed_columns],
    )
