from methods.base import baseMethod
from causallearn.search.ScoreBased.GES import ges

class GESX(baseMethod):
    def __init__(self,**kw_args):
        super().__init__('GES',**kw_args)

    def run(self,data,data_type=None,headers=None,pre_select=None):
        graph = None
        n,d=data.shape
        try:
            Record = ges(data,**self.kwargs)
            graph  = Record['G'].graph
            for i in range(d):
                for j in range(d):
                    if graph[i,j]==-1 and graph[j,i]==1: 
                        graph[i,j]=1
                        graph[j,i]=0
                    elif graph[i,j]==-1 and graph[j,i]==-1: 
                        graph[i,j]=1
                        graph[j,i]=1
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
