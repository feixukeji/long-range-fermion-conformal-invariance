/-
Prints the statement of the main theorem and the axioms used by the principal results.
Run `lake env lean Axioms.lean` after `lake build`.
-/
import Conformal

-- the hypotheses
#print Conformal.WardData
#print Conformal.SpecialWard
-- the theorem
#check @Conformal.mobius_covariance

#print axioms Conformal.mobius_covariance
#print axioms Conformal.inversion_covariance
#print axioms Conformal.Mobius.normalForm
#print axioms Conformal.weak_twist
#print axioms Conformal.eq_of_weak_translation
