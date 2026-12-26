# Changes

## 0.1.0rc9 candidate

- Spatial frames use three translations and three rotations. Saint-Venant torsion remains available. The experimental seventh coordinate and associated mixed solver were removed. Retain a separate rc8 environment for historical inputs. Reassess section assumptions, end restraints, loads and response measures before remodelling. There is no automatic conversion.
- Added H-section geometry and a trilinear steel model with a yield plateau. The examples check section properties, reversed loading and a force-based elastic cantilever independently.
- Added a bilingual rigid-floor example using existing modal and response-spectrum methods. Compute signed story drift within each mode before combination.
- Use this candidate with FireDesignPy rc5 source. FireDesignPy rc4 requires StructDesignPy rc8. Keep the two environments separate.

See the [verification guide](docs/verification.html) and [한국어 검산 목록](docs/ko/verification.html).
