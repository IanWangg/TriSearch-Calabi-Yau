"""Static checks for the 2026-12-20 volume controls and the KKT verifier."""
import numpy as np
import pytest

from eval.sweep.icml_revision_20261220.scripts.certificate import exact_certificate, verify
from eval.sweep.icml_revision_20261220.scripts.local_flip import LocalFlipScore


def test_interior_projection_and_bad_certificates():
    rows = np.array([[1,1],[1,0],[3,1],[0,2], [3,2]])
    cert = exact_certificate(rows,np.array([1.001,0.48]))
    assert np.allclose(np.array(cert['tip']) / cert['denominator'], [1.,.5])
    assert verify(rows, [[0,0,0,6],[0,0,1,2],[1,1,1,24]], cert) == 2
    with pytest.raises(AssertionError):
        verify(rows, [[0,0,0,6]], dict(cert,tip=[1,1]))
    with pytest.raises(AssertionError):
        verify(rows, [[0,0,0,6]], dict(cert,multipliers=[-1]*len(cert['support'])))
    lower = np.array([[1,1,0],[0,0,1],[1,1,1]])
    cert = exact_certificate(lower,np.array([1.,0.,1.]))
    assert np.allclose(np.array(cert['tip']) / cert['denominator'], [.5,.5,1.])


def test_local_score_is_total_reduction_on_changed_face():
    from types import SimpleNamespace
    scorer=LocalFlipScore()
    # The two endpoint counts contribute once to each interior diagonal.
    builder=scorer.builder
    builder.get_static_from_configuration=lambda cfg: SimpleNamespace(label_to_point={i:i for i in range(7)})
    def geometry(cfg, static, face, tri):
        return SimpleNamespace(point_flip_edges=np.full(2,tri[0][0]))
    builder.get_face_geom=geometry
    before=(((0,1,2),((0,1,2),)), ((3,4,5),((3,4,5),)))
    candidates=[(1,((5,3,4),)),(1,((2,3,4),)),(0,((1,2,3),))]
    values,_,_=scorer.score_single_face_mutations(None,before,candidates)
    np.testing.assert_array_equal(values,[0.,1.,-1.])
    with pytest.raises(ValueError):
        scorer.score_single_face_mutations(None,before,candidates,extra_restrictions=[before])
