from methods.base import baseMethod
from methods.globeUtils.gds import GreedyDagSearch, compute_phi

class GLOBEX(baseMethod):
    def __init__(self,**kw_args):
        super().__init__("GLOBE_"+str(kw_args.get('regularize',False)),**kw_args)
        self.globe  = GreedyDagSearch(**kw_args)
        self.scm    = {}
        
    def run(self,data,data_type=None,headers=None,pre_select=None):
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