import importlib.util
import math
import numpy as np
import pytest
import structdesignpy as sd

X, Y, Z = sd.Dof.UX, sd.Dof.UY, sd.Dof.UZ
L, E, A, I = 2., 200e9, .01, 8e-5

def model(element, active):
    ends = ("A", "B")
    supports = [sd.Support(n,d) for n in ends for d in element.node_dofs
                if n=="A" or d not in active]
    return sd.LinearStaticModel(ends,[sd.LinearMember("AB",ends,element)],supports)

def check(element, dof, value, expected, active=None):
    m = model(element, active or [dof])
    eq = sd.LinearAnalysis(m).solve_static([sd.NodalLoad("B",dof,value)]).equilibrium
    assert eq.displacement_glb[m.dofs.index("B",dof)] == pytest.approx(expected,rel=1e-11)
    assert eq.reaction_glb[m.dofs.index("A",dof)] == pytest.approx(-value,rel=1e-11)

@pytest.mark.parametrize("P",[-3000., 3000.])
def test_planar(P):
    beam = sd.ElasticFrame2D((0,0),(L,0),E,A,I)
    check(beam,Y,P,P*L**3/(3*E*I),beam.node_dofs)
    check(beam,X,P,P*L/(E*A))

@pytest.mark.parametrize("P",[-1000., 1000.])
def test_spatial(P):
    frame = sd.ReferenceFrame3D.from_endpoints((0,0,0),(L,0,0),(0,0,1))
    member = sd.ElasticFrame3D(frame,sd.ElasticSection3D(E,80e9,A,I,2*I,3e-5))
    check(member,Y,P,P*L**3/(6*E*I),member.node_dofs)
    check(member,Z,P,P*L**3/(3*E*I),member.node_dofs)
    check(member,sd.Dof.RX,P,P*L/(80e9*3e-5),member.node_dofs)

def test_truss():
    check(sd.ElasticTruss3D([[0,0,0],[L,0,0]],E,A),X,5400.,5400*L/(E*A))

@pytest.mark.parametrize("mode,dof",[("rotation",sd.Dof.RX),("translation",X)])
def test_spring(mode,dof):
    spring = sd.LinearSpring3D((1,0,0),4000.,mode)
    check(spring,dof,12.,.003)
    m = model(spring,[dof])
    sol = sd.LinearAnalysis(m).solve_modes({"AB":np.diag([0.,10.])})
    assert sol.spectrum.frequencies_Hz[0] == pytest.approx(20/(2*math.pi))

def test_member_arity():
    with pytest.raises(ValueError,match="two ordered"):
        sd.LinearMember("old",("A","B","C","D"),object())

@pytest.mark.parametrize("name",["elements.flat_shell","results","elements.fiber_force_based",
                                  "elements.spatial","elements.fiber_bowing","solvers.ambient_session",
                                  "elements.stateful","solvers.spatial_nonlinear"])
def test_scope(name):
    assert importlib.util.find_spec("structdesignpy."+name) is None
