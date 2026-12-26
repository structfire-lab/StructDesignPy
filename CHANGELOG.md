# Changes

## 0.1.0rc10 candidate

- Added static elastic Q4 plate verification with uniform and local pressure, a clamped strip in two orientations and section recovery. The coarse patch-load meshes exceed the example tolerance.
- Added section deformation history checks. Plate dynamics and joint response remain outside this scope.
- Pair with FireDesignPy 0.1.0rc6. Keep earlier compatible versions in a separate environment.

## 0.1.0rc9

- Spatial frames use three translations and three rotations. Saint-Venant torsion remains available. The experimental seventh coordinate and associated mixed solver were removed. Retain a separate rc8 environment for historical inputs. Reassess section assumptions, end restraints, loads and response measures before remodelling. There is no automatic conversion.
- Added H-section geometry and a trilinear steel model with a yield plateau. The examples check section properties, reversed loading and a force-based elastic cantilever independently.
- Added a bilingual rigid-floor example using existing modal and response-spectrum methods. Compute signed story drift within each mode before combination.
- Use this candidate with FireDesignPy rc5 source. FireDesignPy rc4 requires StructDesignPy rc8. Keep the two environments separate.

See the [verification guide](docs/verification.html) and [한국어 검산 목록](docs/ko/verification.html).
