data {
    int<lower=0> n;
    vector[n] self_x;
    vector[n] self_y;
    vector[n] other_x;
    vector[n] other_y;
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
    real<lower=0> lambda;
    real alpha;
    real beta;
}

model {
    // Priors.
    alpha ~ normal(0, 0.5); // 90% probability withiin -1 and 1.
    beta ~ normal(0, 0.5); 
    lambda ~ lognormal(-5.6, 2.11); // Most of the prior mass lies between 0 and 0.1;

    vector[n] Ux; // Utility calculation for choice X
    vector[n] Uy; // Utility calculation for choice Y.

    Ux = self_x - alpha * dX - beta * aX;
    Uy = self_y - alpha * dY - beta * aY;

    choice_x ~ bernoulli_logit(lambda * (Ux - Uy));

}

