library(tidyverse)
library(cmdstanr)
library(posterior)
library(MASS)
library(rethinking)

# Load the data.

d1 <- read.csv("data/BFS2019_choices_exp1.csv") %>% 
  mutate(experiment = 1)

d2 <- read.csv("data/BFS2019_choices_exp2.csv") %>% 
  mutate(experiment = 2)
D <- rbind(d1, d2) %>% 
  filter(dg == 1) %>% # Only the dictator game
  mutate(
    self_alloc = ifelse(choice_x == 1, self_x, self_y),
    other_alloc = ifelse(choice_x == 1, other_x, other_y)
  )

d <- D %>% filter(sid == 102010050706) # Only the first guy.

## --------------------------------------------------
## Plot the payoffs
## --------------------------------------------------
rbind(
  tibble(A = d$self_x, B= d$other_x, type = "X"),
  tibble(A = d$self_y, B = d$other_y, type = "Y")
) %>% mutate(
  round = rep(seq(1, 78), 2)
) %>% ggplot(aes(x = A, y = B))+
  geom_point(shape = 1, size = 2)+
  geom_line(aes(group = round))+
  labs(x = "Payoff for A", y = "Payoff for B")+
  theme_classic()

## --------------------------------------------------

dlist <- list(
  n = nrow(d),
  self_x = d$self_x, self_y = d$self_y,
  other_x = d$other_x, other_y = d$other_y,
  choice_x = d$choice_x
)

# Run the model;

m1 <- cmdstan_model("stan/ch5_allocation_1.stan")
m1Fit <- m1$sample(
  data = dlist, chains = 4, parallel_chains = 4, refresh = 500
)

m1Fit$summary()

## --------------------------------------------------
## Plot the joint distribution of alpha and beta
## --------------------------------------------------

post1 <- m1Fit$draws(
  variables = c('alpha', 'beta'),
  format = "df"
)

post1 %>% 
  sample_n(1000) %>% 
  ggplot(aes(x = alpha, y = beta))+
  geom_point()+
  geom_hline(yintercept = 0, linetype = 2)+
  geom_vline(xintercept = 0, linetype = 2)+
  xlab(expression(mu))+
  ylab(expression(beta))+
  theme_classic()

## --------------------------------------------------



## --------------------------------------------------
## Generative Model.
## --------------------------------------------------
N = 30
MU <- c(0, 0, -5) # means for alpha, beta and log(lambda)
SIGMA <- c(0.45, 0.45, -2) # sd deviation for alpha, beta, log(lambda)

# alpha and beta are negatively correlated but not prior relationship
# of both with log(lambda)
RHO <- matrix(
  c(1, -0.6, 0, -0.6, 1, 0, 0, 0, 1) , nrow = 3
)

COV <- diag(SIGMA) %*% RHO %*% diag(SIGMA)
THETA <- mvrnorm(n = N, MU, COV)


# Extract the allocations.
sim <- data.frame()
sim<- d[5:8]
sim <- sim %>% 
  rowwise() %>% mutate(
  dX = max(c(0,other_x-self_x)),
  dY = max(c(0,other_y-self_y)),
  aX = max(c(0,self_x-other_x)),
  aY = max(c(0,self_y-other_y)))

# Calculate the probability vector Choose X

calc_choose_x<- function(alpha, beta, log_lambda, df) {
  df$Ux = with(df, self_x - alpha * dX - beta * aX)
  df$Uy = with(df, self_y - alpha * dY - beta * aY)
  df$U_diff = with(df, Ux - Uy)
  df <- df %>% rowwise() %>% mutate(
    choice_x = rbinom(1 , size = 1, p = inv_logit(
    exp(log_lambda) * (U_diff)
  ))
  )

  return (
    df
  )
}

## Calculate vector choose_X for all 10 people.
THETA_LIST <- list(
  alpha = THETA[,1], beta = THETA[,2], log_lambda = THETA[, 3]
)


simdf <- pmap_df(THETA_LIST, calc_choose_x, sim)
simdf$id <- rep(seq(1, N, by = 1), each = 78)

## Estimate the Model.
dlist_sim <- with(simdf, list(
  n = nrow(simdf),
  np = length(unique(id)), 
  self_x = self_x, other_x = other_x,
  self_y = self_y, other_y = other_y,
  choice_x = choice_x, id = id
))

m2 <- cmdstan_model("stan/ch5_allocation_2.stan")
m2simFit <- m2$sample(
  chains = 4, parallel_chains = 4, refresh = 100,
  data = dlist_sim
)

## Posterior Predictive Check.

m2simFit_draws <- m2simFit$draws(c('alpha', 'beta', 'lambda'), format = 'df')
means_sim <- summarize_draws(m2simFit_draws, mean)

colnames(THETA) <- c("alpha", 'beta', 'log_lambda')
plot_df <- tibble(
  alpha = means_sim$mean[1:30], 
  beta = means_sim$mean[31:60],
  log_lambda = log(means_sim$mean[61:90]),
) %>% rbind(THETA) %>% 
  mutate(
    Model = rep(c("Estimated","True"), each = 30),
    id = rep(seq(1, 30, 1), 2)
  )

plot_df %>% 
  ggplot(aes(x = alpha, y = beta))+
  geom_point(aes(color = Model), size = 2)+
  geom_line(aes(group = id))+
  theme_bw()

## Plot to see the true vs estimated lambda.
plot_df %>% ggplot(aes(x = id))+
  geom_point(aes(y = log_lambda, color = Model), size = 2)+
  theme_bw()

## --------------------------------------------------


## Multilevel Correlated Model.



ids <- unique(D$sid)
D$id <- sapply(1:nrow(D), function(g) which(ids == D$sid[g])) # ID for each participant


dlist_2 <- list(
  n = nrow(D),
  np = length(unique(D$id)), # no. of participants = 174.
  self_x = D$self_x, self_y = D$self_y,
  other_x = D$other_x, other_y = D$other_y,
  choice_x = D$choice_x,
  id = D$id
)


# Correlated Hierarchical Model.

#m2 <- cmdstan_model("stan/ch5_allocation_2.stan")
#m2Fit <- m2$sample(
# data = dlist_2, chains = 4, parallel_chains = 4, refresh = 100
#)

#m2Fit$save_object('stan/m2Fit.Rds')
m2Fit <- readRDS('stan/m2Fit.Rds')

m2draws <- m2Fit$draws(c('alpha', 'beta', 'lambda'), format = 'df')
means <- summarize_draws(m2draws, mean, ~quantile(.x, probs = c(0.025, 0.975)))

annotate <- tibble(
  x = c(-0.2, -0.2, 0.3, 0.1),
  y = c(-0.1, 0.1, 0.4, -0.2),
  labels = c("Inequality Loving", "Altruistic", "Self-serving", "Inequality Averse")
)

plot_ab <- tibble(
  alpha = means$mean[1:174],
  beta = means$mean[175:348],
  lambda = means$mean[349:522]
) %>% ggplot(aes(x = alpha, y = beta))+
  geom_point(aes(color = lambda), size = 2)+
  geom_hline(yintercept = 0, linetype = 2)+
  geom_vline(xintercept = 0, linetype = 2)+
  geom_text(data = annotate, aes(
    label = labels, x = x, y = y
  ))+
  xlab(expression(alpha))+
  ylab(expression(beta))+
  labs(title = "Distribution of alpha and beta parameters for all 174 individuals.")+
  scale_color_continuous(
    palette = c("#280905", "#740A03", "#C3110C", "#E6501B")
  )+
   theme_bw() +
  theme(panel.grid = element_blank())


ggsave(
  "plot_ab.png", plot = plot_ab, path = './', dpi = 300,
  bg = "white", units = "cm", width = 25, height = 15
 )
# m2fit.RDS contains normal 174 people model.
#m2fit.RDS contains the correlatd feature multilevel model.

m2Fit$summary('Rho_feat')


## Plot the correlation.
tibble(
  prior_corr = rethinking::rlkjcorr(4000, K = 3, eta = 2)[, 1, 2], 
  posterior_corr = m2Fit$draws('Rho_feat', format = 'df')[,4] %>% pull()
) %>% pivot_longer(everything()) %>% 
  ggplot(aes(x = value))+
  geom_density(aes(color = name))+
  theme_bw()


