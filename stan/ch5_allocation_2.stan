data {
    int<lower=0> n;
    int<lower=0> np;
    vector[n] self_x;
    vector[n] self_y;
    vector[n] other_x;
    vector[n] other_y;
    array[n] int<lower=0> id;
    array[n] int<lower=0> choice_x;
    

}

transformed data {
    vector[n] dX;
    vector[n] dY;
    vector[n] aX;
    vector[n] aY;

    dX = fmax(0,other_x - self_x) ; //  Disadvantage in the X choice.
    dY = fmax(0,other_y - self_y); // Disadvantage to me in the Y choice.

    aX = fmax(0,self_x - other_x); // Advantage to me in the X choice.
    aY = fmax(0,self_y - other_y); // Advantage to me in the Y choice.
}

parameters {
    vector[3] mu_feat;
    vector<lower=0>[3] sigmas;
    matrix[3, np] z_feat;
    cholesky_factor_corr[3] L_Rho_feat;
}

transformed parameters {
    matrix[np, 3] v; // the standard deviation and covariance part of standardization
    vector[np] alpha;
    vector[np] beta;
    vector[np] lambda;
    v = (diag_pre_multiply(sigmas, L_Rho_feat) * z_feat)';

    alpha = mu_feat[1] + v[, 1];
    beta = mu_feat[2] + v[, 2];
    lambda = exp(mu_feat[3] + v[, 3]);

}

model {
    mu_feat[1:2] ~ normal(0, 0.45);
    mu_feat[3] ~ normal(-5.6, 2.11);
    to_vector(z_feat) ~ normal(0, 1);
    sigmas ~ exponential(2); // mean of 0.5
    L_Rho_feat ~ lkj_corr_cholesky(2);

    vector[n] Ux; // Utility calculation for choice X
    vector[n] Uy; // Utility calculation for choice Y.

    Ux = self_x - alpha[id] .* dX - beta[id] .* aX;
    Uy = self_y - alpha[id] .* dY - beta[id] .* aY;

    // for (j in 1:n) {
    // Ux[j] = self_x[j] - alpha[id[j]] * dX[j] - beta[id[j]] * aX[j];
    // Uy[j] = self_y[j] - alpha[id[j]] * dY[j] - beta[id[j]] * aY[j];
    // }

    // for (k in 1:n){
    // choice_x[k] ~ bernoulli_logit(lambda[id[k]] * (Ux[k] - Uy[k]));
    // }

    choice_x ~ bernoulli_logit(lambda[id] .* (Ux - Uy));
    

}


generated quantities {
   matrix[3, 3] Rho_feat;
   Rho_feat = multiply_lower_tri_self_transpose(L_Rho_feat);
}

