import concurrent.futures
import time

class baseMethod:
    def __init__(self,method,**kw_args):
        self.kwargs = kw_args
        append = self.kwargs['score_func'] if 'score_func' in self.kwargs.keys() else self.kwargs['indep_test']
        self.name_  = method+"_"+ append
        
    def run(self,data,data_type=None,headers=None,pre_select=None):
        raise NotImplementedError
    
    def timed_run(self,data,data_type=None,headers=None,pre_select=None,minutes=None):
        graph = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.run,data,data_type,headers,pre_select)
            try:
                if minutes is not None:
                    graph  = future.result(timeout=minutes*60)
                else:
                    graph  = future.result()
                
                return graph
            except concurrent.futures.TimeoutError:
                print("Method timeout...")
                return None