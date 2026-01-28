import random
import copy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
from shapely.geometry import LineString, Polygon
from shapely.prepared import prep


class node:
    def __init__(self,x,y):
        self.x = x
        self.y = y
        self.parent = None
        self.distance_to_root = 0.0


class tree:
    def __init__(self, stepSize):
        self.start = None
        self.goal = None
        self.goalTolerance = stepSize
        self.goalTolearnceReached = False
        self.obstacle_coords = [(1,1,2,1), (-3,1,2,1), (1,-1,2,1), (-4,-2,2,1)]
        self.x_min = -4
        self.x_max = 4
        self.y_min = -4
        self.y_max = 4
        self.stepSize = stepSize
        self.path_distance = 0
        self.waypoints = []
        self.allNodes: list[node] = []
        self.robotRadius = 0.43
        self.goalBias = 7
        self.min_node_num = 2000
        self.obstacles = [prep(Polygon([(obs[0],obs[1]), (obs[0]+obs[2],obs[1]), (obs[0]+obs[2],obs[1]+obs[3]), (obs[0],obs[1]+obs[3])]).buffer(self.robotRadius)) for obs in self.obstacle_coords]

    def NPdistance(self,node,point):
        return np.linalg.norm([point[0]-node.x, point[1]-node.y])

    def NNdistance(self,node1,node2):
        return np.linalg.norm([node2.x-node1.x, node2.y-node1.y])

    def randomPoint(self):
        if random.randint(1,self.goalBias) == 1:
            return self.goal
        return (random.uniform(self.x_min,self.x_max),random.uniform(self.y_min,self.y_max))
    

    def closeNodes(self, node) -> list[node]:
        return [n for n in self.allNodes if self.NNdistance(node,n) <= min(6*np.sqrt(np.log(len(self.allNodes)) / (len(self.allNodes))),self.stepSize)]


    def minPathCost(self, node: node, close_nodes: list[node]) -> node:
        return min(filter(lambda n: not self.collision(node,n),close_nodes), key=lambda n: self.NNdistance(n,node) + n.distance_to_root, default = self.closestNode((node.x, node.y)))

    
    def collision(self, node1, node2):
        line = LineString([(node1.x, node1.y), (node2.x,node2.y)])
        for obs in self.obstacles:
            if obs.intersects(line):
                return True
        return False
        

    def steerNode(self,fromNode,toPoint):
        if self.NPdistance(fromNode,toPoint) <= self.stepSize:
            return toPoint
        theta = np.arctan2((toPoint[1] - fromNode.y), (toPoint[0] - fromNode.x))
        return (fromNode.x + self.stepSize*np.cos(theta), fromNode.y + self.stepSize*np.sin(theta))

    def closestNode(self, point):
        return min(self.allNodes, key=lambda node: self.NPdistance(node,point))


    def findGoalPath(self):
        self.waypoints.clear()
        self.goalTolearnceReached = False
        
        self.allNodes.append(node(self.start[0], self.start[1]))
        
        while (not self.goalTolearnceReached) or len(self.allNodes) < self.min_node_num:
            rp = self.randomPoint()
            closest = self.closestNode(rp)
            sn = self.steerNode(closest,rp)
            newNode = node(sn[0],sn[1])
            if not self.collision(newNode, closest):
                cn = self.closeNodes(newNode)
                mpc = self.minPathCost(newNode, cn)
                newNode.parent = mpc
                newNode.distance_to_root = mpc.distance_to_root + self.NNdistance(newNode,mpc)
                if self.NPdistance(newNode, self.goal) <= self.goalTolerance:
                    self.goalTolearnceReached = True
                self.allNodes.append(newNode)
                for n in cn:
                    if n.distance_to_root > newNode.distance_to_root + self.NNdistance(n,newNode) and not self.collision(newNode, n):
                        n.parent = newNode
                        n.distance_to_root = newNode.distance_to_root + self.NNdistance(n,newNode)

        current = min([n for n in self.allNodes if self.NPdistance(n,self.goal) <= self.goalTolerance], key = lambda n: n.distance_to_root)
        

        while current.parent != None:
            self.waypoints.append((current.x,current.y))
            current = current.parent

        self.allNodes.clear()
        self.waypoints.reverse()
        self.waypoints.append((self.goal[0],self.goal[1]))
        return self.waypoints




def plot_tree(tree: tree, starts_and_goals: list[(float,float)]):
    start_time = time.time()
    waypoints = [starts_and_goals[0]]
    for i in range(len(starts_and_goals)-1):
        tree.start = starts_and_goals[i]
        tree.goal = starts_and_goals[i+1]
        waypoints += tree.findGoalPath()

    waypoint_x = [i[0] for i in waypoints]
    waypoint_y = [i[1] for i in waypoints]
    
    end_time = time.time()

    print(f"Number of waypoints: {len(waypoints)}")

    path_lenth = 0
    for i in range(len(waypoints)-1):
        path_lenth += np.sqrt((waypoint_x[i+1]-waypoint_x[i])**2 + (waypoint_y[i+1]-waypoint_y[i])**2)
    print(f"Path length: {path_lenth}")

    print(f"Goal bias: {tree.goalBias}")
    print(f"Minimum tree node number: {tree.min_node_num}") #Move end time up to ignore plot_tree processes and look up how to save path file

    plt.figure()
    ax = plt.gca()
    for obs in tree.obstacle_coords:
        x, y, w, h = obs
        rect = patches.Rectangle((x, y), w, h, linewidth=0, edgecolor='black', facecolor='black')
        ax.add_patch(rect)
        obstacle = Polygon([(obs[0],obs[1]), (obs[0]+obs[2],obs[1]), (obs[0]+obs[2],obs[1]+obs[3]), (obs[0],obs[1]+obs[3])])
        check_radius = obstacle.buffer(tree.robotRadius)
        check_x,check_y = check_radius.exterior.xy
        ax.plot(check_x,check_y, 'b')



    ax.plot(waypoint_x,waypoint_y, 'go--', markersize = 4, zorder = 1)

    goals_x = [i[0] for i in starts_and_goals]
    goals_y = [i[1] for i in starts_and_goals]
    ax.scatter(goals_x, goals_y, zorder = 2)
    ax.scatter(starts_and_goals[0][0], starts_and_goals[0][1], c='red', zorder = 2)

    print(f"Elapsed time: {end_time-start_time:.2f} seconds")
    plt.xlim(1.25*tree.x_min,1.25*tree.x_max)
    plt.ylim(1.25*tree.y_min,1.25*tree.y_max)
    ax.grid(True)
    plt.show()


a = tree(0.5)
starts_and_goals = [(0,0),(4,0),(2,3.46),(-2,3.46),(-4,0),(-2,-3.46),(2,-3.46)]
plot_tree(a, starts_and_goals)





