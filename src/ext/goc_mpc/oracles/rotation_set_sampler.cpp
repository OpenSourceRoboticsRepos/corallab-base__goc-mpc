#include "rotation_set_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include "../expression_tape.hpp"

namespace {

using drake::symbolic::Expression;
using drake::symbolic::Variable;

constexpr int kMaxIterations = 50;
constexpr double kDuplicateAngle = 1e-6;

double RadicalInverse(int i, int base) {
	double inv = 1.0 / base, f = inv, r = 0.0;
	for (; i > 0; i /= base) {
		r += f * (i % base);
		f *= inv;
	}
	return r;
}

// Shoemake's uniform rotation from three numbers in [0, 1).
Eigen::Matrix3d UniformRotation(double u1, double u2, double u3) {
	const double a = std::sqrt(1.0 - u1), b = std::sqrt(u1);
	const Eigen::Quaterniond q(b * std::cos(2.0 * M_PI * u3), a * std::sin(2.0 * M_PI * u2),
				   a * std::cos(2.0 * M_PI * u2), b * std::sin(2.0 * M_PI * u3));
	return q.normalized().toRotationMatrix();
}

Eigen::Matrix3d Skew(const Eigen::Vector3d& w) {
	Eigen::Matrix3d S;
	S << 0.0, -w(2), w(1), w(2), 0.0, -w(0), -w(1), w(0), 0.0;
	return S;
}

Eigen::Matrix<double, 9, 1> Entries(const Eigen::Matrix3d& R) {
	Eigen::Matrix<double, 9, 1> x;
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c) x(3 * r + c) = R(r, c);
	return x;
}

std::unique_ptr<ExpressionTape> Tape(const std::vector<RotationRow>& rows, const drake::VectorX<Variable>& vars) {
	if (rows.empty()) return nullptr;
	drake::VectorX<Expression> e(rows.size());
	for (size_t i = 0; i < rows.size(); ++i) e(i) = rows[i].e;
	return std::make_unique<ExpressionTape>(e, vars);
}

}  // namespace

RotationSetSampler::RotationSetSampler(const drake::VectorX<Variable>& vars, std::vector<RotationRow> rows) {
	if (vars.size() != 9) throw std::invalid_argument("RotationSetSampler: needs the 9 rotation entries");
	for (RotationRow& row : rows) (row.equality ? _equalities : _inequalities).push_back(std::move(row));
	_eq_tape = Tape(_equalities, vars);
	_ineq_tape = Tape(_inequalities, vars);
}

RotationSetSampler::~RotationSetSampler() = default;

bool RotationSetSampler::Project(Eigen::Matrix3d* R) const {
	if (!_eq_tape) return true;
	const int m = _eq_tape->num_rows();
	Eigen::VectorXd g;
	Eigen::MatrixXd dg;
	double lambda = 1e-3;
	auto residual = [&](const Eigen::Matrix3d& Rk) {
		_eq_tape->Eval(Entries(Rk), &g, &dg);
		double worst = 0.0;
		for (int i = 0; i < m; ++i) worst = std::max(worst, std::abs(g(i)) - _equalities[i].tolerance);
		return worst;
	};
	double worst = residual(*R);
	for (int it = 0; it < kMaxIterations && worst > 0.0; ++it) {
		// d(entries)/d(omega_k) at R for R * exp(skew(omega)).
		Eigen::Matrix<double, 9, 3> dR;
		for (int k = 0; k < 3; ++k) dR.col(k) = Entries(*R * Skew(Eigen::Vector3d::Unit(k)));
		const Eigen::MatrixXd J = dg * dR;  // m x 3
		const Eigen::VectorXd r = g;
		bool improved = false;
		for (int tries = 0; tries < 10 && !improved; ++tries) {
			const Eigen::Matrix3d H = J.transpose() * J + lambda * Eigen::Matrix3d::Identity();
			const Eigen::Vector3d step = H.ldlt().solve(-J.transpose() * r);
			const double angle = step.norm();
			const Eigen::Matrix3d Rn =
				angle > 0.0 ? Eigen::Matrix3d(*R * Eigen::AngleAxisd(angle, step / angle).toRotationMatrix()) : *R;
			const Eigen::VectorXd r_old = r;
			const double wn = residual(Rn);
			if (g.squaredNorm() < r_old.squaredNorm()) {
				*R = Rn;
				worst = wn;
				lambda = std::max(1e-9, lambda * 0.3);
				improved = true;
			} else {
				lambda *= 10.0;
				_eq_tape->Eval(Entries(*R), &g, &dg);  // restore g, dg at R
			}
		}
		if (!improved) break;
	}
	return worst <= 0.0;
}

bool RotationSetSampler::Satisfies(const Eigen::Matrix3d& R) const {
	const Eigen::Matrix<double, 9, 1> x = Entries(R);
	Eigen::VectorXd g;
	Eigen::MatrixXd dg;
	if (_eq_tape) {
		_eq_tape->Eval(x, &g, &dg);
		for (int i = 0; i < g.size(); ++i)
			if (!(std::abs(g(i)) <= _equalities[i].tolerance)) return false;
	}
	if (_ineq_tape) {
		_ineq_tape->Eval(x, &g, &dg);
		for (int i = 0; i < g.size(); ++i)
			if (!(g(i) <= _inequalities[i].tolerance)) return false;
	}
	return true;
}

std::vector<Eigen::Matrix3d> RotationSetSampler::Sample(int batch, int size) const {
	std::vector<Eigen::Matrix3d> out;
	for (int i = batch * size + 1; i <= (batch + 1) * size; ++i) {
		Eigen::Matrix3d R = UniformRotation(RadicalInverse(i, 2), RadicalInverse(i, 3), RadicalInverse(i, 5));
		if (!Project(&R) || !Satisfies(R)) continue;
		bool duplicate = false;
		for (const Eigen::Matrix3d& S : out) {
			const double c = std::clamp(0.5 * ((S.transpose() * R).trace() - 1.0), -1.0, 1.0);
			if (std::acos(c) < kDuplicateAngle) {
				duplicate = true;
				break;
			}
		}
		if (!duplicate) out.push_back(R);
	}
	return out;
}
