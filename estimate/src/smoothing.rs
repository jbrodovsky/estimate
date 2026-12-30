//! The Rauch–Tung–Striebel smoother: [`Gaussian::smooth`].

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, OMatrix, RealField};

use crate::FilterError;
use crate::covariance::{Covariance, ObservedDirections};
use crate::gaussian::{Gaussian, reset_covariance, transport_covariance};
use crate::manifold::Manifold;
use crate::model::{GaussianProcess, LinearizeProcess};

impl<T, X, C> Gaussian<X, C>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// Improves this belief with what was learned after it: one step of a Rauch–Tung–Striebel smoother.
    ///
    /// A filter's belief at time $k$ knows the measurements up to $k$. Given the best belief at $k + 1$,
    /// this returns the best one at $k$, which knows all the measurements that the one at $k + 1$ does:
    ///
    /// ```math
    /// \begin{aligned}
    /// x^- &= f(x_k, u_k), \qquad P^- = F P_k F^\top + Q, \qquad G = P_k F^\top (P^-)^{-1} \\
    /// x_k^s &= x_k \boxplus G \left( x_{k+1}^s \boxminus x^- \right) \\
    /// P_k^s &= (I - G F) P_k (I - G F)^\top + G \left( P_{k+1}^s + Q \right) G^\top
    /// \end{aligned}
    /// ```
    ///
    /// Run it from the end of a recording to its start. The last belief is the filter's own, which already
    /// knows everything, and each result is `next` for the step before.
    ///
    /// # What to keep
    ///
    /// The filter knows nothing of smoothing. While it runs, copy its belief before every
    /// [`predict`](crate::filter::Predict::predict), and keep that prediction's input, and its model if it
    /// changes. The measurements aren't needed.
    ///
    /// To know the state a few steps late instead of at the end, a fixed-lag smoother, keep the last $L$
    /// beliefs and run back over those after each update.
    ///
    /// # Only after a Kalman filter
    ///
    /// The beliefs must be those of a [`KalmanFilter`](crate::gaussian::KalmanFilter), as KF, EKF or ESKF. This
    /// method computes its prediction $x^-, P^-$ again, and takes the difference to `next` for news from later
    /// measurements. An [`UnscentedKalmanFilter`](crate::gaussian::UnscentedKalmanFilter) predicts with sigma
    /// points, and for a nonlinear model that is another prediction. The difference between the two would
    /// count as news, and move and widen the belief even without a measurement. The type of the belief is the
    /// same, so the compiler can't refuse it.
    ///
    /// # On a manifold
    ///
    /// The covariance of `next` lives in the tangent space at its own mean, and is moved to the one at
    /// $x^-$; the result is moved to the one at $x_k^s$. As in an EKF that is a first-order approximation.
    /// It is exact for a linear model on $\mathbb{R}^n$, where the results are those of a least-squares fit
    /// to all the measurements at once.
    ///
    /// # Arguments
    ///
    /// * `model` - The model that the Kalman filter predicted with from $k$ to $k + 1$.
    /// * `input` - The input $u_k$ of that prediction.
    /// * `next` - The smoothed belief at $k + 1$, or the filter's own if that is the last.
    ///
    /// # Returns
    ///
    /// The smoothed belief at $k$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the model or a result is not finite, and
    /// [`FilterError::NotPositiveDefinite`] if $P^-$ is indefinite. A singular $P^-$ is no error: what is
    /// known exactly stays as it is.
    ///
    /// # Examples
    ///
    /// Where was a walker who takes steps of about 1 m, between two fixes?
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::filter::{Filter, Predict, Update};
    /// use estimate::gaussian::Kf;
    /// use estimate::model::{LinearMeasurement, LinearProcess};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let walk = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(1.0))?;
    /// let fix = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1e-6))?;
    /// let no_input = Vector1::zeros();
    ///
    /// let mut filter = Kf::new(Vector1::new(0.0_f64), Dense::new(Matrix1::new(1e-6))?)?;
    /// let start = filter.belief().clone();
    /// filter.predict(&walk, &no_input)?;
    /// let middle = filter.belief().clone();
    /// filter.predict(&walk, &no_input)?;
    /// filter.update(&fix, &Vector1::new(3.0))?;
    ///
    /// // The filter guessed that they had stayed at 0. Looking back, they were half way.
    /// let middle = middle.smooth(&walk, &no_input, filter.belief())?;
    /// assert!((middle.mean().x - 1.5).abs() < 1e-5);
    /// assert!((middle.covariance().dense().x - 0.5).abs() < 1e-5);
    /// let start = start.smooth(&walk, &no_input, &middle)?;
    /// assert!(start.mean().x.abs() < 1e-5);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn smooth<P>(&self, model: &P, input: &P::Input, next: &Self) -> Result<Self, FilterError>
    where
        P: GaussianProcess<X> + LinearizeProcess<X>,
    {
        let filtered = self.covariance().dense();
        let transition_jacobian = model.transition_jacobian(self.mean(), input)?;
        let process_noise = model.process_noise(self.mean(), input);
        // F P. Its transpose is P Fᵀ, since P is symmetric.
        let carried = &transition_jacobian * &filtered;
        let predicted = Self::new(
            model.transition(self.mean(), input),
            self.covariance()
                .with_dense(&carried * transition_jacobian.transpose() + &process_noise)?,
        )?;
        let gain = smoother_gain(carried, &predicted.covariance().dense())?;

        let correction = next.mean().boxminus(predicted.mean());
        let next_covariance = transport_covariance(&predicted, next, &correction)?;
        let mean = self.mean().boxplus(&(&gain * correction));
        let mut covariance = self.covariance().clone();
        let kept = OMatrix::<T, X::Dim, X::Dim>::identity() - &gain * transition_jacobian;
        covariance.propagate(&kept, &(&gain * (next_covariance + process_noise) * gain.transpose()))?;
        reset_covariance(self.mean(), &mean, &mut covariance)?;
        Self::new(mean, covariance)
    }
}

/// The smoother's gain $G = P F^\top (P^-)^{+}$, from $F P$ and $P^-$.
///
/// With the whitening $W$ of $P^-$, $(P^-)^{+} = W^\top W$ on the range of $P^-$, and the columns of $F P$ are
/// in it. So a state component that is known exactly takes no part, instead of being an error.
fn smoother_gain<T, N>(
    carried: OMatrix<T, N, N>,
    predicted_covariance: &OMatrix<T, N, N>,
) -> Result<OMatrix<T, N, N>, FilterError>
where
    T: RealField,
    N: DimName,
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    let observed = ObservedDirections::new(predicted_covariance)?;
    let whitening = observed.whiten(OMatrix::<T, N, N>::identity())?;
    Ok(observed.whiten(carried)?.tr_mul(&whitening))
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use nalgebra::{
        DefaultAllocator, Matrix1, Matrix1x2, Matrix2, SMatrix, SVector, U0, U1, U2, Vector1, Vector2, Vector3,
        allocator::Allocator,
    };
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use crate::FilterError;
    use crate::consistency::nees;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Filter, Predict, Update};
    use crate::gaussian::{Ekf, Gaussian, Kf};
    use crate::manifold::Manifold;
    use crate::manifold::so2::So2;
    use crate::model::{
        GaussianProcess, LinearMeasurement, LinearProcess, LinearizeProcess, ProcessModel, StateMatrix,
    };
    use crate::test_models::{Attitude, Drift, Pose, Whole, covariance, perturb};

    type Belief<X> = Gaussian<X, Dense<f64, <X as Manifold>::Dim>>;
    type Walk = LinearProcess<f64, U2, U0>;

    /// The beliefs of a whole recording, from those a filter had before each prediction and its last.
    fn smooth_all<X, P>(filtered: &[Belief<X>], models: &[P]) -> Vec<Belief<X>>
    where
        X: Manifold<Scalar = f64>,
        P: GaussianProcess<X, Input = ()> + LinearizeProcess<X>,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        let mut smoothed = std::vec![filtered.last().unwrap().clone()];
        for (belief, model) in filtered.iter().zip(models).rev() {
            let next = smoothed.last().unwrap();
            smoothed.push(belief.smooth(model, &(), next).unwrap());
        }
        smoothed.reverse();
        smoothed
    }

    /// A linear model without an input.
    #[derive(Clone, Debug)]
    struct Linear(Walk);

    impl ProcessModel<Vector2<f64>> for Linear {
        type Input = ();
    }
    impl GaussianProcess<Vector2<f64>> for Linear {
        fn transition(&self, state: &Vector2<f64>, _input: &()) -> Vector2<f64> {
            self.0.transition(state, &SVector::zeros())
        }
        fn process_noise(&self, state: &Vector2<f64>, _input: &()) -> Matrix2<f64> {
            self.0.process_noise(state, &SVector::zeros())
        }
    }
    impl LinearizeProcess<Vector2<f64>> for Linear {
        fn transition_jacobian(&self, _state: &Vector2<f64>, _input: &()) -> Result<Matrix2<f64>, FilterError> {
            Ok(*self.0.transition_matrix())
        }
    }

    fn linear(transition: Matrix2<f64>, process_noise: Matrix2<f64>) -> Linear {
        Linear(LinearProcess::new(transition, SMatrix::zeros(), process_noise).unwrap())
    }

    fn spd() -> impl Strategy<Value = Matrix2<f64>> {
        prop::array::uniform4(-1.5..1.5_f64).prop_map(|entries| {
            let root = Matrix2::from_column_slice(&entries);
            root * root.transpose() + Matrix2::identity() * 0.05
        })
    }

    /// One step of a linear problem: $F$, $Q$, the row $H$, $R$ and the reading $z$.
    type Step = (Matrix2<f64>, Matrix2<f64>, Matrix1x2<f64>, f64, f64);

    fn step() -> impl Strategy<Value = Step> {
        (
            prop::array::uniform4(-1.5..1.5_f64).prop_map(|entries| Matrix2::from_column_slice(&entries)),
            spd(),
            prop::array::uniform2(-2.0..2.0_f64).prop_map(|entries| Matrix1x2::new(entries[0], entries[1])),
            0.05..2.0_f64,
            -5.0..5.0_f64,
        )
    }

    /// Where each of the five states starts in the stack of them all.
    const STARTS: [usize; 5] = [0, 2, 4, 6, 8];

    /// The least-squares fit of all five states to the prior, the motion and the readings at once: the
    /// means and covariances of the posterior $p(x_{0:4} \mid z_{1:4})$.
    fn batch(mean: &Vector2<f64>, prior: &Matrix2<f64>, steps: &[Step; 4]) -> (SVector<f64, 10>, SMatrix<f64, 10, 10>) {
        let mut information = SMatrix::<f64, 10, 10>::zeros();
        let mut vector = SVector::<f64, 10>::zeros();
        let prior_information = prior.try_inverse().unwrap();
        information.fixed_view_mut::<2, 2>(0, 0).copy_from(&prior_information);
        vector.fixed_rows_mut::<2>(0).copy_from(&(prior_information * mean));
        for (start, (transition, noise, row, variance, reading)) in STARTS.into_iter().zip(steps) {
            let next = start.saturating_add(2);
            // The residual x' - F x is N(0, Q).
            let mut motion = SMatrix::<f64, 2, 10>::zeros();
            motion.fixed_view_mut::<2, 2>(0, start).copy_from(&-transition);
            motion.fixed_view_mut::<2, 2>(0, next).fill_with_identity();
            information += motion.transpose() * noise.try_inverse().unwrap() * motion;
            let mut observed = SMatrix::<f64, 1, 10>::zeros();
            observed.fixed_view_mut::<1, 2>(0, next).copy_from(row);
            information += observed.transpose() * observed / *variance;
            vector += observed.transpose() * (*reading / variance);
        }
        let covariance = information.cholesky().unwrap().inverse();
        (covariance * vector, covariance)
    }

    /// The filter's beliefs before each prediction and at the end, and the models.
    fn filter_all(
        mean: Vector2<f64>,
        prior: Matrix2<f64>,
        steps: &[Step; 4],
    ) -> (Vec<Belief<Vector2<f64>>>, Vec<Linear>) {
        let mut filter = Kf::new(mean, Dense::new(prior).unwrap()).unwrap();
        let mut beliefs = std::vec![filter.belief().clone()];
        let mut models = Vec::new();
        for (transition, noise, row, variance, reading) in steps {
            let motion = linear(*transition, *noise);
            let sensor = LinearMeasurement::new(*row, Matrix1::new(*variance)).unwrap();
            filter.predict(&motion, &()).unwrap();
            filter.update(&sensor, &Vector1::new(*reading)).unwrap();
            beliefs.push(filter.belief().clone());
            models.push(motion);
        }
        (beliefs, models)
    }

    proptest! {
        /// On a linear problem, smoothing is the least-squares fit to everything at once.
        #[test]
        fn agrees_with_the_batch_solution(
            mean in prop::array::uniform2(-3.0..3.0_f64),
            prior in spd(),
            steps in prop::array::uniform4(step()),
        ) {
            let mean = Vector2::from(mean);
            let (means, covariances) = batch(&mean, &prior, &steps);
            let (filtered, models) = filter_all(mean, prior, &steps);
            for (start, belief) in STARTS.into_iter().zip(smooth_all(&filtered, &models)) {
                let expected = means.fixed_rows::<2>(start).into_owned();
                let covariance = covariances.fixed_view::<2, 2>(start, start).into_owned();
                prop_assert!((belief.mean() - expected).norm() < 1e-8 * (1.0 + expected.norm()), "mean {start}");
                prop_assert!(
                    (belief.covariance().dense() - covariance).norm() < 1e-8 * covariance.norm(),
                    "covariance {start}: {} against {covariance}", belief.covariance().dense()
                );
            }
        }

        /// Knowing more never makes a variance larger.
        #[test]
        fn never_knows_less_than_the_filter(prior in spd(), steps in prop::array::uniform4(step())) {
            let (filtered, models) = filter_all(Vector2::zeros(), prior, &steps);
            for (before, after) in filtered.iter().zip(smooth_all(&filtered, &models)) {
                let gained = before.covariance().dense() - after.covariance().dense();
                prop_assert!(gained.symmetric_eigenvalues().min() > -1e-9 * before.covariance().dense().norm());
            }
        }
    }

    /// Without process noise the state never moves, so at every time the best estimate is the last one.
    /// On a manifold that also checks both moves between tangent spaces, since they must cancel.
    fn check_constant_state<X, F>(mut filter: F, truth: &X)
    where
        X: Manifold<Scalar = f64>,
        F: Filter<State = X, Belief = Belief<X>> + Predict<Drift<f64>> + Update<Whole<f64>>,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        let mut rng = Pcg64Mcg::new(151);
        let mut beliefs = std::vec![filter.belief().clone()];
        for _ in 0..5 {
            filter.predict(&Drift(0.0), &()).unwrap();
            filter.update(&Whole(0.1), &perturb(truth, &0.1, &mut rng)).unwrap();
            beliefs.push(filter.belief().clone());
        }
        let last = filter.belief().clone();
        for belief in smooth_all(&beliefs, &[Drift(0.0); 5]) {
            let distance = belief.mean().boxminus(last.mean()).norm();
            assert!(distance < 1e-8, "{distance}");
            let (found, expected): (StateMatrix<X>, StateMatrix<X>) =
                (belief.covariance().dense(), last.covariance().dense());
            assert!(
                (&found - &expected).norm() < 1e-8 * expected.norm(),
                "{found}{expected}"
            );
        }
    }

    #[test]
    fn a_state_that_never_moves_gets_its_last_estimate_everywhere() {
        let position = Vector2::new(3.0, -4.0);
        check_constant_state(Ekf::new(Vector2::zeros(), covariance(9.0)).unwrap(), &position);
        let attitude = Attitude::<f64>::identity().boxplus(&Vector3::new(0.5, 1.0, -1.0));
        check_constant_state(Ekf::new(Attitude::identity(), covariance(1.0)).unwrap(), &attitude);
        // The heading is next to ±π.
        let at = |heading, east| Pose {
            heading: So2::from_radians(heading),
            position: Vector2::new(east, 5.0),
        };
        check_constant_state(Ekf::new(at(-3.0, 99.0), covariance(0.5)).unwrap(), &at(3.1, 100.0));
    }

    /// On $SO(3)$, 200 runs of 30 steps with errors up to half a radian: the smoothed beliefs are honest,
    /// and closer than the filtered ones.
    #[test]
    fn is_consistent_on_rotations() {
        let (runs, steps) = (200, 30);
        let (drift, sensor) = (Drift(0.01), Whole(0.05));
        let mut rng = Pcg64Mcg::new(152);
        let mut sums = [(0.0, 0.0); 2];
        for _ in 0..runs {
            let start = Attitude::<f64>::identity().boxplus(&Vector3::new(0.3, -2.0, 1.0));
            let mut truths = std::vec![perturb(&start, &0.05, &mut rng)];
            let mut filter = Ekf::new(start, covariance(0.05)).unwrap().with_covariance_reset(true);
            let mut beliefs = std::vec![filter.belief().clone()];
            for _ in 0..steps {
                let truth = perturb(truths.last().unwrap(), &drift.0, &mut rng);
                filter.predict(&drift, &()).unwrap();
                filter.update(&sensor, &perturb(&truth, &sensor.0, &mut rng)).unwrap();
                beliefs.push(filter.belief().clone());
                truths.push(truth);
            }
            let models = std::vec![drift; steps];
            for (sum, beliefs) in sums.iter_mut().zip([smooth_all(&beliefs, &models), beliefs]) {
                for (belief, truth) in beliefs.iter().zip(&truths) {
                    sum.0 += nees(belief.mean(), &belief.covariance().dense(), truth).unwrap();
                    sum.1 += truth.boxminus(belief.mean()).norm_squared();
                }
            }
        }
        let count = f64::from(runs) * 31.0;
        let [(nees_sum, smoothed_error), (_, filtered_error)] = sums;
        assert!((2.85..3.15).contains(&(nees_sum / count)), "NEES {}", nees_sum / count);
        assert!(
            smoothed_error < 0.75 * filtered_error,
            "{smoothed_error} against {filtered_error}"
        );
    }

    /// A component that is known exactly makes $P^-$ singular. It stays as it is, and the other is
    /// smoothed as if it were alone.
    #[test]
    fn what_is_known_exactly_stays() {
        let motion = linear(Matrix2::identity(), Matrix2::new(1.0, 0.0, 0.0, 0.0));
        let belief = |x: f64, variance: f64| -> Belief<Vector2<f64>> {
            Gaussian::new(
                Vector2::new(x, 7.0),
                Dense::new(Matrix2::new(variance, 0.0, 0.0, 0.0)).unwrap(),
            )
            .unwrap()
        };
        let smoothed = belief(0.0, 1.0).smooth(&motion, &(), &belief(3.0, 0.0)).unwrap();
        // Two unit variances share the distance.
        assert!((smoothed.mean() - Vector2::new(1.5, 7.0)).norm() < 1e-12);
        assert!((smoothed.covariance().dense() - Matrix2::new(0.5, 0.0, 0.0, 0.0)).norm() < 1e-12);
    }

    /// If the later belief is only the prediction, there is nothing to learn from it.
    #[test]
    fn a_prediction_teaches_nothing() {
        let motion = linear(Matrix2::new(1.0, 0.1, 0.0, 1.0), Matrix2::identity() * 1e-3);
        let mut filter = Kf::new(
            Vector2::new(1e3, -2.0),
            Dense::new(Matrix2::new(4.0, 1.0, 1.0, 2.0)).unwrap(),
        )
        .unwrap();
        let before = filter.belief().clone();
        filter.predict(&motion, &()).unwrap();
        let smoothed = before.smooth(&motion, &(), filter.belief()).unwrap();
        assert!((smoothed.mean() - before.mean()).norm() < 1e-12);
        assert!((smoothed.covariance().dense() - before.covariance().dense()).norm() < 1e-12);
    }

    /// $f(x) = x + x^2$ without noise.
    #[derive(Clone, Debug)]
    struct Parabola;

    impl ProcessModel<Vector1<f64>> for Parabola {
        type Input = ();
    }
    impl GaussianProcess<Vector1<f64>> for Parabola {
        fn transition(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
            state.map(|x| x + x * x)
        }
        fn process_noise(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
            Matrix1::zeros()
        }
    }
    impl LinearizeProcess<Vector1<f64>> for Parabola {}

    /// The same for an EKF whose model is strongly curved: the prediction computed again is the filter's.
    #[test]
    fn a_nonlinear_prediction_teaches_nothing() {
        for mean in [0.0, 0.7, -3.0] {
            let mut filter = Ekf::new(Vector1::new(mean), covariance(1.0)).unwrap();
            let before = filter.belief().clone();
            filter.predict(&Parabola, &()).unwrap();
            let smoothed = before.smooth(&Parabola, &(), filter.belief()).unwrap();
            assert!((smoothed.mean() - before.mean()).norm() < 1e-12);
            assert!((smoothed.covariance().dense() - before.covariance().dense()).norm() < 1e-12);
        }
    }

    /// Position in kilometres and a bias in micrometres, in single precision.
    #[test]
    fn single_precision_and_mixed_units() {
        let units = Matrix2::new(1e3_f32, 0.0, 0.0, 1e-6);
        let motion = LinearProcess::<f32, U2, U1>::new(
            Matrix2::identity(),
            SMatrix::zeros(),
            units * Matrix2::new(1.0, 0.0, 0.0, 1.0) * units,
        )
        .unwrap();
        let belief = |mean: Vector2<f32>, variance: f32| {
            Gaussian::new(units * mean, Dense::new(units * units * variance).unwrap()).unwrap()
        };
        let next = belief(Vector2::new(3.0, -3.0), 1e-6);
        let smoothed = belief(Vector2::zeros(), 1.0)
            .smooth(&motion, &Vector1::zeros(), &next)
            .unwrap();
        assert!((smoothed.mean().x / 1.5e3 - 1.0).abs() < 1e-5);
        assert!((smoothed.mean().y / -1.5e-6 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn bad_inputs_are_errors() {
        let good: Belief<Vector2<f64>> = Gaussian::new(Vector2::zeros(), covariance(1.0)).unwrap();
        let indefinite = linear(Matrix2::identity(), Matrix2::new(-5.0, 0.0, 0.0, 1.0));
        assert_eq!(
            good.smooth(&indefinite, &(), &good),
            Err(FilterError::NotPositiveDefinite)
        );
        let motion = linear(Matrix2::identity() * 1e200, Matrix2::identity());
        let far = Gaussian::new(Vector2::repeat(1e200), covariance(1.0)).unwrap();
        assert_eq!(far.smooth(&motion, &(), &good), Err(FilterError::NonFinite));
        let still = Drift(f64::NAN);
        let attitude: Belief<Attitude<f64>> = Gaussian::new(Attitude::identity(), covariance(1.0)).unwrap();
        assert_eq!(attitude.smooth(&still, &(), &attitude), Err(FilterError::NonFinite));
    }
}
