#!/usr/bin/env python3
"""One geometry for reference surfaces, analytic LiDAR and collision evaluation."""
from pathlib import Path
import json
import numpy as np
import yaml

DEFAULT_CONFIG=Path(__file__).resolve().parents[2]/'config/transition.yaml'

class Geometry:
    def __init__(self,variant='smooth',config=None):
        if variant not in ('smooth','structured'):raise ValueError('scene_variant must be smooth or structured')
        self.config=yaml.safe_load(Path(config or DEFAULT_CONFIG).read_text());self.variant=variant
        if variant=='structured':self.config['regions'][1]['name']='Structured channel'
        self.rects=[];self.columns=self.config['columns'];self.h=self.config['height']
        # Rectangle: normal axis, plane value, ranges on the two other axes, semantic label.
        def add(axis,value,lo,hi,label):self.rects.append((axis,float(value),np.array(lo,float),np.array(hi,float),label))
        for region in self.config['regions']:
            a,b=region['x'];w=region['half_width']
            for z in [0.,self.h]:add(2,z,[a,-w],[b,w],'ceiling' if z else 'floor')
        for x in [0.,65.]:add(0,x,[-4,0],[4,self.h],'end_wall')
        # Shoulder faces close only y in [2,4], leaving the central opening clear.
        for x in [10.,50.]:
            for sign in [-1,1]:add(0,x,[min(sign*2,sign*4),0],[max(sign*2,sign*4),self.h],'shoulder')
        for sign in [-1,1]:
            for a,b in [(0,10),(50,65)]:add(1,sign*4,[a,0],[b,self.h],'wall')
            gaps=[]
            if variant=='structured':
                g=self.config['grooves']
                gaps=[(float(x-g['width']/2),float(x+g['width']/2)) for x in np.arange(g['first'],g['last']+.001,g['pitch'])]
            current=10.
            for a,b in gaps:
                add(1,sign*2,[current,0],[a,self.h],'wall')
                add(1,sign*(2+g['depth']),[a,0],[b,self.h],'groove_back')
                for x in [a,b]:add(0,x,[min(sign*2,sign*(2+g['depth'])),0],[max(sign*2,sign*(2+g['depth'])),self.h],'groove_edge')
                # Recess has a real floor and roof, adjoining the main horizontal surfaces.
                for z in [0.,self.h]:add(2,z,[a,min(sign*2,sign*(2+g['depth']))],[b,max(sign*2,sign*(2+g['depth']))],'ceiling' if z else 'floor')
                current=b
            add(1,sign*2,[current,0],[50,self.h],'wall')
    def corners(self,rect):
        axis,value,lo,hi,label=rect;other=[j for j in range(3) if j!=axis]
        pts=np.zeros((4,3));pts[:,axis]=value
        pts[:,other]=[[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]]
        return pts
    def surfaces(self,roof=True):
        """Polygon collection directly from the physical definition."""
        result=[(self.corners(r),r[4]) for r in self.rects if roof or r[4]!='ceiling']
        theta=np.linspace(0,2*np.pi,49)
        for x,y,r in self.columns:
            for a,b in zip(theta[:-1],theta[1:]):result.append((np.array([[x+r*np.cos(a),y+r*np.sin(a),0],[x+r*np.cos(b),y+r*np.sin(b),0],[x+r*np.cos(b),y+r*np.sin(b),self.h],[x+r*np.cos(a),y+r*np.sin(a),self.h]]),'column'))
            result.append((np.c_[x+r*np.cos(theta[:-1]),y+r*np.sin(theta[:-1]),np.full(len(theta)-1,self.h)],'column'))
        return result
    def points(self,step=None,roof=True):
        step=step or self.config['map_step'];out=[]
        for axis,value,lo,hi,label in self.rects:
            if not roof and label=='ceiling':continue
            u,v=np.meshgrid(np.linspace(lo[0],hi[0],max(2,int(np.ceil((hi[0]-lo[0])/step))+1)),np.linspace(lo[1],hi[1],max(2,int(np.ceil((hi[1]-lo[1])/step))+1)))
            p=np.zeros((u.size,3));p[:,axis]=value;other=[j for j in range(3) if j!=axis];p[:,other]=np.c_[u.ravel(),v.ravel()];out.append(p)
        for x,y,r in self.columns:
            a,z=np.meshgrid(np.linspace(0,2*np.pi,int(np.ceil(2*np.pi*r/step))+1),np.linspace(0,self.h,int(self.h/step)+1));out.append(np.c_[x+r*np.cos(a.ravel()),y+r*np.sin(a.ravel()),z.ravel()])
        return np.vstack(out).astype(np.float32)
    def cast(self,origin,directions,max_range=None):
        hit=np.full(len(directions),np.inf);max_range=max_range or self.config['lidar']['range']
        for axis,value,lo,hi,_ in self.rects:
            if abs(value-origin[axis])>max_range:continue
            d=directions[:,axis];t=np.divide(value-origin[axis],d,out=np.full(len(d),np.inf),where=abs(d)>1e-10)
            other=[j for j in range(3) if j!=axis]
            with np.errstate(invalid='ignore'):
                uv=origin[other]+t[:,None]*directions[:,other]
            valid=(t>1e-7)&(t<hit)&(uv>=lo-1e-8).all(axis=1)&(uv<=hi+1e-8).all(axis=1)
            hit=np.where(valid,t,hit)
        aa=(directions[:,:2]**2).sum(axis=1)
        for x,y,r in self.columns:
            if np.linalg.norm(origin[:2]-[x,y])-r>max_range:continue
            delta=origin[:2]-[x,y];bb=2*(directions[:,:2]@delta);cc=delta@delta-r*r;disc=bb*bb-4*aa*cc
            t=np.divide(-bb-np.sqrt(np.maximum(disc,0)),2*aa,out=np.full(len(aa),np.inf),where=aa>1e-10)
            with np.errstate(invalid='ignore'):z=origin[2]+t*directions[:,2]
            valid=(disc>=0)&(t>1e-7)&(z>=0)&(z<=self.h);hit=np.minimum(hit,np.where(valid,t,np.inf))
        return hit,(hit>=self.config['lidar']['min_range'])&(hit<=max_range)
    def clearance(self,points,radius=0.):
        p=np.atleast_2d(points);distance=np.full(len(p),np.inf)
        for axis,value,lo,hi,_ in self.rects:
            other=[j for j in range(3) if j!=axis];uv=p[:,other]
            d=np.maximum(lo-uv,0)+np.maximum(uv-hi,0)
            distance=np.minimum(distance,np.sqrt((p[:,axis]-value)**2+(d*d).sum(axis=1)))
        for x,y,r in self.columns:
            dxy=np.linalg.norm(p[:,:2]-[x,y],axis=1)-r;dz=np.maximum(-p[:,2],p[:,2]-self.h)
            distance=np.minimum(distance,np.hypot(np.maximum(dxy,0),np.maximum(dz,0))+np.minimum(np.maximum(dxy,dz),0))
        width=np.where((p[:,0]>=10)&(p[:,0]<=50),2.,4.)
        if self.variant=='structured':
            g=self.config['grooves']
            for x in np.arange(g['first'],g['last']+.001,g['pitch']):width=np.where(abs(p[:,0]-x)<=g['width']/2,2+g['depth'],width)
        outside=(p[:,0]<0)|(p[:,0]>65)|(abs(p[:,1])>width)|(p[:,2]<0)|(p[:,2]>self.h)
        distance=np.where(outside,-abs(distance),distance)
        return distance-radius
    def validate(self):
        """Connectivity at flight height with conservative body+inflation margin."""
        from scipy.ndimage import label
        x=np.linspace(0,65,651);y=np.linspace(-4,4,81);xx,yy=np.meshgrid(x,y);p=np.c_[xx.ravel(),yy.ravel(),np.full(xx.size,1.2)]
        margin=self.config['body_radius']+self.config['planner_inflation'];free=(self.clearance(p,margin)>0).reshape(xx.shape);labels,_=label(free)
        def at(v):return labels[np.argmin(abs(y-v[1])),np.argmin(abs(x-v[0]))]
        s,g=self.config['start'],self.config['goal'];connected=at(s)>0 and at(s)==at(g)
        # At x=30 (farther than range from both ends), axial rays have no return
        # for smooth; structured must return axial support from groove edges.
        dirs=np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]])
        hit,valid=self.cast(np.array([30.,0,1.2]),dirs)
        joins={str(x):bool(self.clearance([[x,0,1.2]],self.config['body_radius'])[0]>0) for x in [9.99,10,10.01,49.99,50,50.01]}
        return dict(variant=self.variant,connected_with_body_plus_inflation=bool(connected),conservative_margin_m=margin,start_body_clearance_m=float(self.clearance([s],self.config['body_radius'])[0]),goal_body_clearance_m=float(self.clearance([g],self.config['body_radius'])[0]),open_joins=joins,centre_cardinal_hits_m=[float(h) if v else None for h,v in zip(hit,valid)],column_adjustments=[],rectangle_count=len(self.rects),reference_point_count=len(self.points()))

def export_layout(geometry,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle,Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    output=Path(output);output.mkdir(parents=True,exist_ok=True);c=geometry.config
    (output/'geometry.json').write_text(json.dumps(dict(config=c,variant=geometry.variant,rectangles=[dict(axis=a,value=v,lo=lo.tolist(),hi=hi.tolist(),kind=k) for a,v,lo,hi,k in geometry.rects],validation=geometry.validate()),indent=2))
    fig,ax=plt.subplots(figsize=(18,5))
    for reg in c['regions']:
        a,b=reg['x'];w=reg['half_width'];ax.add_patch(Rectangle((a,-w),b-a,2*w,facecolor=reg['color'],alpha=.3));ax.text((a+b)/2,4.8,reg['name']+'  '+str(int(b-a))+' m',ha='center',fontsize=12)
    for a,v,lo,hi,k in geometry.rects:
        if a==1:ax.plot([lo[0],hi[0]],[v,v],color='#324b60',lw=2)
        if a==0:ax.plot([v,v],[lo[0],hi[0]],color='#324b60',lw=2)
    for x,y,r in geometry.columns:ax.add_patch(Circle((x,y),r,color='#bd6246'));ax.text(x,y+.65,'(%g, %g)'%(x,y),fontsize=8,ha='center')
    for name,col in [('start','green'),('goal','red')]:
        x,y,z=c[name];ax.scatter(x,y,c=col,s=65,zorder=4);ax.annotate(name.upper()+' (%g,%g,%g)'%(x,y,z),(x,y),xytext=(x, -5.3 if name=='start' else -6),arrowprops=dict(arrowstyle='->'),ha='center')
    for x,w in [(1,8),(30,4),(64,8)]:ax.annotate('',(x,-w/2),(x,w/2),arrowprops=dict(arrowstyle='<->',color='gray'));ax.text(x+.4,0,str(w)+' m',color='gray')
    ax.set(xlim=(-1,67),ylim=(-7,6),xlabel='x (m)',ylabel='y (m)',title='Entrance obstacles → '+geometry.variant+' channel → Exit obstacles   |   roof height 3 m');ax.set_aspect('equal');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/'layout_top.png',dpi=160);plt.close(fig)
    fig=plt.figure(figsize=(18,7));ax=fig.add_subplot(111,projection='3d');polys=geometry.surfaces(roof=False)
    colors=[('#c7d9df' if k=='floor' else '#c57a54' if k=='column' else '#67859a') for _,k in polys]
    triangles=[];triangle_colors=[]
    for (poly,kind),color in zip(polys,colors):
        for i in range(1,len(poly)-1):triangles.append(poly[[0,i,i+1]]);triangle_colors.append(color)
    coll=Poly3DCollection(triangles,facecolors=triangle_colors,edgecolors='#425c69',linewidths=.2,alpha=.48);ax.add_collection3d(coll)
    for reg in c['regions']:
        a,b=reg['x'];ax.text((a+b)/2,0,4,reg['name'],ha='center')
    for name,col in [('start','green'),('goal','red')]:
        p=c[name];ax.scatter(*p,color=col,s=65);ax.text(*np.array(p)+[0,0,.5],name.upper(),color=col)
    ax.set(xlim=(-1,66),ylim=(-5,5),zlim=(0,5),xlabel='x (m)',ylabel='y (m)',zlabel='z (m)',title=geometry.variant+' — physical geometry, ceiling hidden for display only');ax.set_box_aspect((65,12,10));ax.view_init(elev=48,azim=-75);ax.dist=10;fig.tight_layout();fig.savefig(output/'layout_oblique.png',dpi=160);plt.close(fig)
