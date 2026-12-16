use super::*;

type MultiplicityFreeTreePairBlockRows<S> = Vec<Vec<(FusionTreePairKey, S)>>;

fn multiplicity_free_foldright_tree_pair_stepwise_oracle<R>(
    rule: &R,
    tree_pair: &FusionTreePairKey,
) -> Result<Vec<(FusionTreePairKey, R::Scalar)>, CoreError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Add<Output = R::Scalar> + Mul<Output = R::Scalar>,
{
    let codomain = tree_pair.codomain_tree();
    if codomain.uncoupled().is_empty() {
        return Err(CoreError::MalformedFusionTree {
            message: "foldright requires at least one codomain leg",
        });
    }
    let a = codomain.uncoupled()[0];
    let is_dual_a = codomain
        .is_dual()
        .first()
        .copied()
        .ok_or(CoreError::MalformedFusionTree {
            message: "codomain tree is missing the first duality flag",
        })?;
    let kappa = rule.frobenius_schur_phase_scalar(a);
    let c = codomain.coupled();

    let mut terms = FusionTermAccumulator::new();
    for (codomain_prime, coeff1) in
        multiplicity_free_multi_fmove_tree_stepwise_oracle(rule, codomain)?
    {
        let b = codomain_prime.coupled();
        let a_symbol = rule.a_symbol_scalar(a, b, c);
        let coeff0 = rule.sqrt_dim_scalar(c) * rule.inv_sqrt_dim_scalar(b);
        for (domain_prime, coeff2) in multiplicity_free_multi_fmove_inv_tree_stepwise_oracle(
            rule,
            rule.dual(a),
            b,
            tree_pair.domain_tree(),
            !is_dual_a,
        )? {
            let mut coefficient =
                coeff0.clone() * (coeff2).conj() * a_symbol.clone() * coeff1.clone();
            if is_dual_a {
                coefficient = coefficient * kappa.clone();
            }
            terms.push(
                FusionTreePairKey::pair(codomain_prime.clone(), domain_prime),
                coefficient,
            );
        }
    }
    Ok(terms.into_vec())
}

fn multiplicity_free_foldleft_tree_pair_stepwise_oracle<R>(
    rule: &R,
    tree_pair: &FusionTreePairKey,
) -> Result<Vec<(FusionTreePairKey, R::Scalar)>, CoreError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Add<Output = R::Scalar> + Mul<Output = R::Scalar>,
{
    let swapped = FusionTreePairKey::pair(
        tree_pair.domain_tree().clone(),
        tree_pair.codomain_tree().clone(),
    );
    Ok(
        multiplicity_free_foldright_tree_pair_stepwise_oracle(rule, &swapped)?
            .into_iter()
            .map(|(folded, coefficient)| {
                (
                    FusionTreePairKey::pair(
                        folded.domain_tree().clone(),
                        folded.codomain_tree().clone(),
                    ),
                    (coefficient).conj(),
                )
            })
            .collect(),
    )
}

fn multiplicity_free_cycle_clockwise_tree_pair_stepwise_oracle<R>(
    rule: &R,
    tree_pair: &FusionTreePairKey,
) -> Result<Vec<(FusionTreePairKey, R::Scalar)>, CoreError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Add<Output = R::Scalar> + Mul<Output = R::Scalar>,
{
    let first: Vec<_> = if tree_pair.codomain_tree().uncoupled().is_empty() {
        multiplicity_free_bendleft_tree_pair(rule, tree_pair)?
            .into_iter()
            .collect()
    } else {
        multiplicity_free_foldright_tree_pair_stepwise_oracle(rule, tree_pair)?
    };
    if tree_pair.codomain_tree().uncoupled().is_empty() {
        compose_terms(first, |key| {
            multiplicity_free_foldright_tree_pair_stepwise_oracle(rule, key)
        })
    } else {
        compose_terms(first, |key| multiplicity_free_bendleft_tree_pair(rule, key))
    }
}

fn multiplicity_free_cycle_anticlockwise_tree_pair_stepwise_oracle<R>(
    rule: &R,
    tree_pair: &FusionTreePairKey,
) -> Result<Vec<(FusionTreePairKey, R::Scalar)>, CoreError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Add<Output = R::Scalar> + Mul<Output = R::Scalar>,
{
    let first: Vec<_> = if tree_pair.domain_tree().uncoupled().is_empty() {
        multiplicity_free_bendright_tree_pair(rule, tree_pair)?
            .into_iter()
            .collect()
    } else {
        multiplicity_free_foldleft_tree_pair_stepwise_oracle(rule, tree_pair)?
    };
    if tree_pair.domain_tree().uncoupled().is_empty() {
        compose_terms(first, |key| {
            multiplicity_free_foldleft_tree_pair_stepwise_oracle(rule, key)
        })
    } else {
        compose_terms(first, |key| {
            multiplicity_free_bendright_tree_pair(rule, key)
        })
    }
}

pub(super) fn multiplicity_free_transpose_tree_pair_block_full_key_oracle<R>(
    rule: &R,
    src_keys: &[FusionTreePairKey],
    codomain_permutation: &[usize],
    domain_permutation: &[usize],
) -> Result<MultiplicityFreeTreePairBlockRows<R::Scalar>, CoreError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Add<Output = R::Scalar> + Mul<Output = R::Scalar>,
{
    let Some(group) = validate_tree_pair_block_group_for_rule(rule, src_keys)? else {
        return Ok(Vec::new());
    };
    let prepared = PreparedTreePairOperation::prepare_transpose(
        group.codomain_rank,
        group.domain_rank,
        codomain_permutation,
        domain_permutation,
    )?;
    let cycle = match &prepared.plan {
        PreparedTreePairPlan::Identity => {
            return Ok(src_keys
                .iter()
                .map(|key| vec![(key.clone(), R::Scalar::one())])
                .collect());
        }
        PreparedTreePairPlan::Repartition => None,
        PreparedTreePairPlan::Transpose { direction, count } => Some((*direction, *count)),
        PreparedTreePairPlan::Braid(_)
        | PreparedTreePairPlan::SimpleBraid(_)
        | PreparedTreePairPlan::UniqueBraid(_) => {
            unreachable!("transpose preparation cannot create a braid plan")
        }
    };

    let num_src = src_keys.len();
    let mut columns = DenseColumns::with_capacity(num_src, num_src);
    for source in 0..num_src {
        let row = columns.push_empty_row();
        columns.row_mut(row)[source] = Some(R::Scalar::one());
    }

    let repartitioned = repartition_loop(
        (src_keys.to_vec(), columns),
        group.codomain_rank,
        prepared.target_codomain_rank,
        |(basis, columns), bend| {
            compose_block_terms(&basis, &columns, |key, terms| {
                terms.extend(match bend {
                    Bend::Left => multiplicity_free_bendleft_tree_pair(rule, key),
                    Bend::Right => multiplicity_free_bendright_tree_pair(rule, key),
                }?);
                Ok(())
            })
        },
    )?;
    let (basis, columns) = run_cycles(repartitioned, cycle, |(basis, columns), direction| {
        compose_block_terms(&basis, &columns, |key, terms| {
            terms.extend(match direction {
                PreparedCycleDirection::Clockwise => {
                    multiplicity_free_cycle_clockwise_tree_pair_stepwise_oracle(rule, key)
                }
                PreparedCycleDirection::Anticlockwise => {
                    multiplicity_free_cycle_anticlockwise_tree_pair_stepwise_oracle(rule, key)
                }
            }?);
            Ok(())
        })
    })?;

    Ok(columns.source_rows(|row| basis[row].clone()))
}
