#ifndef VARIABLES_HPP
#define VARIABLES_HPP

#include <ilcplex/ilocplex.h>
#include <map>
#include <vector>
#include "../../inc/translator.hpp"
#include <unordered_set>
#include <tuple>
#include "../../inc/common_variables.hpp"

typedef IloArray<IloBoolVarArray> BoolVarMatrix;
typedef IloArray<IloArray<IloBoolVarArray>> BoolVar3DMatrix;

typedef struct
{
    bool is3D;
    bool isLast;
    BoolVarMatrix a;
    BoolVarMatrix u;
    BoolVarMatrix c;
    BoolVar3DMatrix u_3D;
    BoolVar3DMatrix c_3D;
    nodeDataMap node_map;

} GlobalVariablesLayers;

struct ImageBatch {
    int row_start;  // Starting row of the batch
    int row_end;    // Ending row of the batch (exclusive)
    int cols;       // Image width (number of columns)
    int channel;    // Image channel (depth = 1 for each batch)
    std::unordered_set<int> pixels;  // Set of pixel indices in the batch
    std::unordered_set<int> rows;

    ImageBatch(int r_start, int r_end, int c, int ch)
        : row_start(r_start), row_end(r_end), cols(c), channel(ch) {}

    void print() const {
        std::cout << "Batch from row " << row_start << " to " << row_end 
                  << ", Columns: " << cols << ", Channel: " << channel 
                  << ", Pixels: ";
        for (int pixel : pixels) {
            std::cout << pixel << " ";
        }
        std::cout << ", Rows: ";
        for (int row : rows) {
            std::cout << row << " ";
        }
        std::cout << std::endl;
    }
};

struct CoalescedBlock {
    std::unordered_set<int> pixels;  // Set of pixels in the block
    int startIdx;                    // Starting index of the block
    int endIdx;                      // Ending index of the block

    // Constructor to initialize the block
    CoalescedBlock(int start, int end)
        : startIdx(start), endIdx(end) {}

    // Helper function to print the block
    void print() const {
        std::cout << "Block from " << startIdx << " to " << endIdx << ": ";
        for (int pixel : pixels) {
            std::cout << pixel << " ";
        }
        std::cout << "\n";
    }
};

struct TupleHash {
    template <typename T>
    static inline void hash_combine(std::size_t& seed, const T& val) {
        seed ^= std::hash<T>{}(val) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }

    std::size_t operator()(const std::tuple<int, int, int>& t) const {
        std::size_t seed = 0;
        hash_combine(seed, std::get<0>(t));
        hash_combine(seed, std::get<1>(t));
        hash_combine(seed, std::get<2>(t));
        return seed;
    }
};

extern std::unordered_map<std::tuple<int, int, int>, bool, TupleHash> u_3DHasConstraint;

BoolVarMatrix createAVars(IloEnv env, const std::vector<Node>& node_list, int numCores);

BoolVarMatrix createUVars(IloEnv env, int numCores, int pixels);
BoolVarMatrix createUVars_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches);
BoolVar3DMatrix createUVars3D(IloEnv env, int numCores, int pixels);
BoolVar3DMatrix createUVars3D_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches);

BoolVarMatrix createCVars(IloEnv env, int numCores, int pixels, PlatformParameters& params);
BoolVarMatrix createCVars_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches, PlatformParameters& params);
BoolVar3DMatrix createCVars3D(IloEnv env, int numCores, int pixels, PlatformParameters& params);
BoolVar3DMatrix createCVars3D_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches, PlatformParameters& params);

std::vector<std::vector<bool>> extractSolution(IloCplex& cplex, const BoolVarMatrix& vars, int numCores);
BoolMatrix convertToBoolMatrix(const BoolVarMatrix& cplexMatrix, IloCplex& cplex);
void printBoolMatrix(const BoolMatrix& matrix);
Bool3DMatrix convertToBoolMatrix3D(const BoolVar3DMatrix& cplexMatrix3D, IloCplex& cplex);
std::vector<ImageBatch> generateImageBatches(int imageHeight, int imageWidth, int imageDepth, int kernelSize, int stride);
std::vector<CoalescedBlock> createCoalescedBlocks(int totalPixels, int coalescedBlockSize);
void resizeBoolMatrix(BoolMatrix& matrix, int newRows, int depth);

#endif // VARIABLES_HPP