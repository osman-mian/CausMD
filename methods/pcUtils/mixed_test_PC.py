from tigramite.pcmci import PCMCI

import numpy as np

from joblib import Parallel, delayed


class MixedTestPCMCI(PCMCI):
    """
    Extends the PCMCI class to accommodate mixed data types (continuous and discrete) for causal discovery.
    Provides methods for running conditional independence tests considering the specific characteristics of the data.
    Used for running the variants PC-M and PC-P in the paper.
    """
    
    def __init__(self, dataframe,
                 cond_ind_test,
                 disc_cond_ind_test=None, 
                 mixed_cond_ind_test=None, 
                 verbosity=0):
        """
        Initializes the MixedTestPCMCI class with specific tests for discrete and continuous data.

        Parameters:
        - dataframe: DataFrame containing the observational data.
        - cond_ind_test: A conditional independence test suited for continuous data.
        - disc_cond_ind_test: A conditional independence test specifically for discrete data.
        - verbosity: Integer level of verbosity to control the output of diagnostic messages.
        """
        # Init base class
        PCMCI.__init__(self, dataframe=dataframe, 
                        cond_ind_test=cond_ind_test,
                        verbosity=verbosity)

        self.disc_cond_ind_test = disc_cond_ind_test
        self.mixed_cond_ind_test = mixed_cond_ind_test

        self.mixed_cond_ind_test.dataframe = self.disc_cond_ind_test.dataframe = self.cond_ind_test.dataframe = dataframe

    
    def _run_pcalg_test(self, graph, i, abstau, j, S, lagged_parents, max_conds_py,
                        max_conds_px, max_conds_px_lagged, tau_max, alpha_or_thres=None):
        """
        Custom implementation to handle conditional independence testing by considering both continuous and discrete variables.
        For more details, see Tigramite documentation.
        """
        # Perform independence test adding lagged parents
        if lagged_parents is not None:
            conds_y = lagged_parents[j][:max_conds_py]
            # Get the conditions for node i
            if abstau == 0:
                conds_x = lagged_parents[i][:max_conds_px]
            else:
                if max_conds_px_lagged is None:
                    conds_x = lagged_parents[i][:max_conds_px]
                else:
                    conds_x = lagged_parents[i][:max_conds_px_lagged]

        else:
            conds_y = conds_x = []
        # Shift the conditions for X by tau
        conds_x_lagged = [(k, -abstau + k_tau) for k, k_tau in conds_x]

        Z = [node for node in S]
        Z += [node for node in conds_y if
              node != (i, -abstau) and node not in Z]
        # Remove overlapping nodes between conds_x_lagged and conds_y
        Z += [node for node in conds_x_lagged if node not in Z]

        # If middle mark is '-', then set pval=0
        if graph[i,j,abstau] != "" and graph[i,j,abstau][1] == '-':
            val = 1. 
            pval = 0.
            dependent = True
        else:
            X=[(i, -abstau)]
            Y=[(j, 0)]
            Z=Z
            tau_max=tau_max
            
            (array, xyz, XYZ, data_type) = self.cond_ind_test._get_array(
                                            X=X, Y=Y, Z=Z, tau_max=tau_max)
            # Modification: select the appropriate conditional independence test if data is mixed-type or continuous
            if np.all(data_type == 1) and self.disc_cond_ind_test is not None:
                    val, pval, dependent = self.disc_cond_ind_test.run_test(X=X, Y=Y,
                                                    Z=Z, tau_max=tau_max,
                                                    alpha_or_thres=alpha_or_thres,
                                                    # verbosity=self.verbosity
                                                    )
            elif np.any(data_type == 1) and self.mixed_cond_ind_test is not None:
                    val, pval, dependent = self.mixed_cond_ind_test.run_test(X=X, Y=Y,
                                                    Z=Z, tau_max=tau_max,
                                                    alpha_or_thres=alpha_or_thres,
                                                    # verbosity=self.verbosity
                                                    )
            else:
                val, pval, dependent = self.cond_ind_test.run_test(X=X, Y=Y,
                                                    Z=Z, tau_max=tau_max,
                                                    alpha_or_thres=alpha_or_thres,
                                                    # verbosity=self.verbosity
                                                    )
        return val, pval, Z, dependent

    def run_pcalg_non_timeseries_data(self, pc_alpha=0.01,
                                      tau_max=0,
                  max_conds_dim=None, max_combinations=None, 
                  contemp_collider_rule='majority',
                  conflict_resolution=True, link_assumptions=None):
        """
        Runs the PC algorithm adapted for non-time-series data by setting both tau_min and tau_max to 0. 
        This effectively transforms the algorithm to analyze contemporaneous links only.
        For more details, see Tigramite documentation. 
        """
        results = self.run_pcalg(pc_alpha=pc_alpha, tau_min=0, tau_max=0, 
                    max_conds_dim=max_conds_dim, max_combinations=max_combinations,
                  mode='standard', contemp_collider_rule=contemp_collider_rule,
                  conflict_resolution=conflict_resolution, link_assumptions=link_assumptions)

        # Remove tau-dimension
        old_sepsets = results['sepsets'].copy()
        results['sepsets'] = {}
        for old_sepset in old_sepsets:
           new_sepset = (old_sepset[0][0], old_sepset[1])
           conds = [cond[0] for cond in old_sepsets[old_sepset]]

           results['sepsets'][new_sepset] = conds

        ambiguous_triples = results['ambiguous_triples'].copy()
        results['ambiguous_triples'] = []
        for triple in ambiguous_triples:
           new_triple = (triple[0][0], triple[1], triple[2])

           results['ambiguous_triples'].append(new_triple)
        
        self.pc_results = results
        return results
    
    # def run_bootstrap_of(self, method, method_args,
    #                     boot_samples=100,
    #                     boot_blocklength=1,
    #                     conf_lev=0.9, seed=None):
    #     """Runs chosen method on bootstrap samples drawn from DataFrame.

    #     Bootstraps for tau=0 are drawn from [2xtau_max, ..., T] and all lagged
    #     variables constructed in DataFrame.construct_array are consistently
    #     shifted with respect to this bootstrap sample to ensure that lagged
    #     relations in the bootstrap sample are preserved.

    #     The function returns summary_results and all_results (containing the
    #     individual bootstrap results). summary_results contains
    #     val_matrix_mean and val_matrix_interval, the latter containing the
    #     confidence bounds for conf_lev. If the method also returns a graph,
    #     then 'most_frequent_links' containing the most frequent link outcome
    #     (specific link type) in each entry of graph, as well
    #     as 'link_frequency', containing the occurence frequency of the most
    #     frequent link outcome, are returned.

    #     Assumes that method uses cond_ind_test.run_test() function with cut_off
    #     = '2xtau_max'.

    #     Utilizes parallelization via joblib.

    #     Parameters
    #     ----------
    #     method : str
    #         Chosen method among valid functions in PCMCI.
    #     method_args : dict
    #         Arguments passed to method.
    #     boot_samples : int
    #         Number of bootstrap samples to draw.
    #     boot_blocklength : int, optional (default: 1)
    #         Block length for block-bootstrap.
    #     conf_lev : float, optional (default: 0.9)
    #         Two-sided confidence interval for summary results.
    #     seed : int, optional(default = None)
    #         Seed for RandomState (default_rng)

    #     Returns
    #     -------
    #     Dictionary of summary results and results for every bootstrap sample.
    #     """

    #     valid_methods = ['run_pc_stable',
    #                       'run_mci',
    #                       'get_lagged_dependencies',
    #                       'run_fullci',
    #                       'run_bivci',
    #                       'run_pcmci',
    #                       'run_pcalg',
    #                       'run_pcalg_non_timeseries_data',
    #                       'run_pcmciplus',
    #                       'run_lpcmci',
    #                       'run_jpcmciplus',
    #                       ]
    #     if method not in valid_methods:
    #         raise ValueError("method must be one of %s" % str(valid_methods))

    #     T = self.dataframe.largest_time_step
    #     seed_sequence = np.random.SeedSequence(seed)
    #     #global_random_state = np.random.default_rng(seed)

    #     # Extract tau_max to construct bootstrap draws
    #     if 'tau_max' not in method_args:
    #         raise ValueError("tau_max must be explicitely set in method_args.")
    #     tau_max = method_args['tau_max']

    #     if self.cond_ind_test.recycle_residuals:
    #         # recycle_residuals clashes with bootstrap draws...
    #         raise ValueError("cond_ind_test.recycle_residuals must be False.")

    #     if self.verbosity > 0:
    #         print("\n##\n## Running Bootstrap of %s " % method +
    #               "\n##\n" +
    #               "\nboot_samples = %s \n" % boot_samples +
    #               "\nboot_blocklength = %s \n" % boot_blocklength
    #               )

    #     # Set bootstrap attribute to be passed to dataframe
    #     self.dataframe.bootstrap = {}
    #     self.dataframe.bootstrap['boot_blocklength'] = boot_blocklength

    #     boot_results = {}
    #     #for b in range(boot_samples):
    #         # Generate random state for this boot and set it in dataframe
    #         # which will generate a draw with replacement
    #         #boot_seed = global_random_state.integers(0, boot_samples, 1)
    #         #boot_random_state = np.random.default_rng(boot_seed)
    #         #self.dataframe.bootstrap['random_state'] = boot_random_state

    #     child_seeds = seed_sequence.spawn(boot_samples)

    #     aggregated_results = Parallel(n_jobs=1)(
    #         delayed(self.parallelized_bootstraps)(method, method_args, boot_seed=child_seeds[b]) for
    #         b in range(boot_samples))

    #     for b in range(boot_samples):
    #         # Aggregate val_matrix and other arrays to new arrays with
    #         # boot_samples as first dimension. Lists and other objects
    #         # are stored in dictionary
    #         boot_res = aggregated_results[b]
    #         for key in boot_res:
    #             res_item = boot_res[key]
    #             if type(res_item) is np.ndarray:
    #                 if b == 0:
    #                     boot_results[key] = np.empty((boot_samples,) 
    #                                                  + res_item.shape,
    #                                                  dtype=res_item.dtype) 
    #                 boot_results[key][b] = res_item
    #             else:
    #                 if b == 0:
    #                     boot_results[key] = {}
    #                 boot_results[key][b] = res_item

    #     # Generate summary results
    #     summary_results = self.return_summary_results(results=boot_results, 
    #                                                   conf_lev=conf_lev)

    #     # Reset bootstrap to None
    #     self.dataframe.bootstrap = None

    #     return {'summary_results': summary_results, 
    #             'boot_results': boot_results}