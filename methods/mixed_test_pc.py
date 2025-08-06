from methods.base import baseMethod
from methods.pcUtils.mixed_test_PC import MixedTestPCMCI

import numpy as np


from tigramite import data_processing as pp
from tigramite.independence_tests.robust_parcorr import RobustParCorr
from tigramite.independence_tests.regressionCI import RegressionCI
from tigramite.independence_tests.gsquared import Gsquared


class MixedTestPC(baseMethod):
    def __init__(self,**kw_args):
        self.kwargs = kw_args
        # super().__init__('MixedTestPC',**kw_args)
        self.name_  = "MixedTestPC_"+ self.kwargs['cond_indep_test'] + "_" + self.kwargs['mixed_cond_ind_test'] + "_" + self.kwargs['disc_cond_ind_test']
        if self.kwargs['cond_indep_test'] == 'robust_parcorr':
            self.cond_indep_test = RobustParCorr()
        if self.kwargs['mixed_cond_ind_test'] == 'regressionCI':
            self.mixed_cond_ind_test = RegressionCI()
        if self.kwargs['disc_cond_ind_test'] == 'gsquared':
            self.disc_cond_ind_test = Gsquared()
        
    def run(self,data,data_type=None,headers=None,pre_select=None):
        n,d   = data.shape
        graph = None
        if data_type is None:
            raise ValueError("data_type as a 0 1 matrix (0 - cont, 1 - disc) must be provided for MixedTestPC method.")
        
        # try:
        self.dataframe = pp.DataFrame(data=data, data_type=data_type, var_names=headers)

        pcmci = MixedTestPCMCI(dataframe=self.dataframe, cond_ind_test=self.cond_indep_test,
                                disc_cond_ind_test=self.disc_cond_ind_test,
                                mixed_cond_ind_test=self.mixed_cond_ind_test,
                                verbosity=0)
        
        results = pcmci.run_pcalg_non_timeseries_data(pc_alpha=self.kwargs['alpha'])

    
        # rsults = pcmci.run_pcalg_non_timeseries_data()
        graph = np.zeros((results['graph'].shape[0], results['graph'].shape[1]), dtype=int)
        for i in range(results['graph'].shape[0]):
            for j in range(results['graph'].shape[1]):
                if results['graph'][i, j] == '-->':
                    graph[i, j] = 1
                elif results['graph'][i, j] == 'o-o':
                    graph[i, j] = 1
                    graph[j, i] = 1
                elif results['graph'][i, j] == '<--':
                    graph[j, i] = 1


        # except Exception as e:
        #     print("Error running "+self.name_+": ")
        #     print(e)

        return graph
    

    def get_confidence(self, data, pa, ch):
        boot_samples = 2

        pcmci = MixedTestPCMCI(dataframe=self.dataframe, cond_ind_test=self.cond_indep_test,
                                mixed_cond_ind_test=self.mixed_cond_ind_test,
                                disc_cond_ind_test=self.disc_cond_ind_test,
                                verbosity=0)
        # Call bootstrap for the chosen method (here 'run_pcmciplus') and pass method arguments  
        results = pcmci.run_bootstrap_of(
                method='run_pcalg_non_timeseries_data', 
                method_args={'pc_alpha': self.kwargs['alpha'], 'tau_max': 0},
                boot_samples=boot_samples,
                seed=123)
        

        # Output graph, link frequencies (confidence measure), and mean test statistic values (val_mat)
        boot_linkfreq = results['summary_results']['link_frequency']
        boot_graph = results['summary_results']['most_frequent_links']
        val_mat = results['summary_results']['val_matrix_mean']

        return boot_linkfreq