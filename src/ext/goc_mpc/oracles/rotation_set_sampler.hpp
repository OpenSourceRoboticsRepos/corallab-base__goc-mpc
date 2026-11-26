#pragma once

#include <memory>
#include <vector>

#include <Eigen/Core>
#include <drake/common/symbolic/expression.h>

class ExpressionTape;

// One constraint on a rotation's entries: e == 0 or e <= 0, each within
// `tolerance`.
struct RotationRow {
	drake::symbolic::Expression e;
	bool equality = true;
	double tolerance = 1e-6;
};

// Rotations satisfying a set of rows over their nine entries (`vars`, row
// major). A batch is Halton points on SO(3), each projected onto the
// equality rows by damped Gauss-Newton over a rotation increment (so it
// stays a rotation), and kept when every row holds. An equality set with
// several solution branches (a free sign, a product of factors) is covered
// branch by branch, whichever each point projects to.
class RotationSetSampler {
public:
	// Throws when a row uses an operation ExpressionTape can't compile.
	RotationSetSampler(const drake::VectorX<drake::symbolic::Variable>& vars, std::vector<RotationRow> rows);
	~RotationSetSampler();

	// Batch `batch` (Halton points batch * size + 1 .. (batch + 1) * size)
	// of rotations keeping every row, duplicates (within 1e-6 rad) removed.
	std::vector<Eigen::Matrix3d> Sample(int batch, int size) const;

	// Whether every row holds at R.
	bool Satisfies(const Eigen::Matrix3d& R) const;

	// R projected onto the equality rows, or false when it doesn't converge.
	bool Project(Eigen::Matrix3d* R) const;

private:
	std::vector<RotationRow> _equalities, _inequalities;
	std::unique_ptr<ExpressionTape> _eq_tape, _ineq_tape;
};
