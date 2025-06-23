import numpy as np
import networkx as nx
from methods.base import baseMethod

from causallearn.search.PermutationBased.GRaSP import grasp
class GRASPX(baseMethod):
    def __init__(self,**kw_args):
        super().__init__('GRASP',**kw_args)
        
    def run(self,data,headers=None):
        n,d   = data.shape
        graph = None
        try:
            G      = grasp(data,**self.kwargs)
            graph  = G.graph
            for i in range(d):
                for j in range(d):
                    if graph[i,j]==-1 and graph[j,i]==1: 
                        graph[i,j]=1
                        graph[j,i]=0
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
    
'''

class GRASPX:
    def __init__(self,**kw_args):
        self.kwargs = kw_args
        self.name_ = "GRASP_" + self.kwargs['score_func']
        
    def timed_run(self,data,headers=None,minutes=None,truth=None):
        n,d   = data.shape
        graph = None
        
        #scale allowed computation time with dims
        #5 nodes: 10 minutes
        #10 nodes: 20 minutes
        #15 nodes: 30 minutes
        
        timeout_seconds = ((d/5) * 10) * 60 if minutes is None else minutes * 60

        
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(grasp,data,**self.kwargs)
            try:
                G = future.result(timeout=timeout_seconds)
                graph  = G.graph
                
                for i in range(d):
                    for j in range(d):
                        if graph[i,j]==-1 and graph[j,i]==1: 
                            graph[i,j]=1
                            graph[j,i]=0
                return graph
            except concurrent.futures.TimeoutError:
                print("Method timeout...")
                return None
            
            return graph
        
    def run(self,data,headers=None,truth=None):
        n,d   = data.shape
        graph = None
        try:
            G      = grasp(data,**self.kwargs)
            graph  = G.graph
            
            for i in range(d):
                for j in range(d):
                    if graph[i,j]==-1 and graph[j,i]==1: 
                        graph[i,j]=1
                        graph[j,i]=0
            
            if truth is None: return graph
            
            graph    = np.abs(graph)
            
            #orient undirected edges correctly to give this method an advantage
            for i in range(d):
                for j in range(i+1,d):
                    if graph[i,j]==1 and graph[j,i]==1:
                        if truth[i,j]==1: graph[j,i]=0
                        if truth[j,i]==1: graph[i,j]=0
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
    
    
    

    
from pc.PC import pc
class PCX:
    def __init__(self,**kw_args):
        self.kwargs = kw_args
        self.name_ = "PC_"+self.kwargs['indep_test']+"      "
        
    def timed_run(self,data,headers=None,minutes=None,truth=None):
        n,d   = data.shape
        graph = None
        
        #scale allowed computation time with dims
        #5 nodes: 10 minutes
        #10 nodes: 20 minutes
        #15 nodes: 30 minutes
        
        timeout_seconds = ((d/5) * 10) * 60 if minutes is None else minutes * 60

        
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(pc,data,show_progress=False,**self.kwargs)
            try:
                Record = future.result(timeout=timeout_seconds)
                graph  = Record.G.graph
                return graph
            except concurrent.futures.TimeoutError:
                print("Method timeout...")
                return None
            
            return graph
    
        
    def run(self,data,headers=None,truth=None):
        n,d   = data.shape
        graph = None
        try:
            Record = pc(data,show_progress=False,**self.kwargs)
            graph  = Record.G.graph
            
            for i in range(d):
                for j in range(d):
                    if graph[i,j]==-1 and graph[j,i]==1: 
                        graph[i,j]=1
                        graph[j,i]=0
                    elif graph[i,j]==-1 and graph[j,i]==-1: 
                        graph[i,j]=1
                        graph[j,i]=1

            if truth is None: return graph
            
            graph    = np.abs(graph)
            
            #orient undirected edges correctly to give this method an advantage
            for i in range(d):
                for j in range(i+1,d):
                    if graph[i,j]==1 and graph[j,i]==1:
                        if truth[i,j]==1: graph[j,i]=0
                        if truth[j,i]==1: graph[i,j]=0

            
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
    

from globe.gds import GreedyDagSearch, compute_phi
class GLOBEX:
    def __init__(self,**kw_args):
        self.kwargs = kw_args
        self.name_  = "GLOBE_"+ self.kwargs.get('score_func','default')+"_"+str(self.kwargs.get('regularize',False))
        self.globe  = GreedyDagSearch(**self.kwargs)
        self.scm    = {}
        
        
    def timed_run(self,data,headers=None,minutes=None,truth=None):
        n,d   = data.shape
        graph = None
        
        #scale allowed computation time with dims
        #5 nodes: 10 minutes
        #10 nodes: 20 minutes
        #15 nodes: 30 minutes
        
        timeout_seconds = ((d/5) * 10) * 60 if minutes is None else minutes * 60

        if headers is None:
            headers = [i for i in range(d)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.globe.learn,data,headers,None)
            try:
                graph = future.result(timeout=timeout_seconds)
                return graph
            except concurrent.futures.TimeoutError:
                print("Method timeout...")
                return None
            
            return graph
        
    def run(self,data,headers=None,truth=None,pre_select=None):
        n,d   = data.shape
        graph = None
        try:
            graph  = self.globe.learn(data,headers,pre_select)
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
    
    
    def get_confidence(self,data,pa,ch):
        conf = None
        try:
            pa.sort()
            conf = self.globe.compute_confidence(data,pa,ch)
        except Exception as e:
            print("Error getting confidence from "+self.name_+": ")
            print(e)

        return conf
    

from topic.topic import Topic
class TOPICX:
    
    def __init__(self,**kw_args):
        self.kwargs = kw_args
        self.name_  = "Topic_"+ self.kwargs.get('score_func','default')+"_"+str(self.kwargs.get('regularize',False))

        
    def run(self,data,headers=None,truth=None, pre_select=None):
        graph = None
        try:
            top = Topic(**self.kwargs)
            g, _ = top.fit(data)
            graph = nx.to_numpy_array(g)
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
        
    def timed_run(self,data,headers=None,minutes=None,truth=None):
        n,d   = data.shape
        graph = None
        
        #scale allowed computation time with dims
        #5 nodes: 10 minutes
        #10 nodes: 20 minutes
        #15 nodes: 30 minutes
        
        timeout_seconds = ((d/5) * 10) * 60 if minutes is None else minutes * 60

        
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            top = Topic(**self.kwargs)
            future = executor.submit(top.fit,data)
            try:
                g      = future.result(timeout=timeout_seconds)[0]
                graph  = nx.to_numpy_array(g)
                return graph
            except concurrent.futures.TimeoutError:
                print(self.name_," timeout...")
                return None
            
        return graph
        
    
    
#'''