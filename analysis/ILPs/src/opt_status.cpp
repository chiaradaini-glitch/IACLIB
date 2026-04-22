#include "../inc/opt_status.hpp"

std::ostream &operator << ( std::ostream& strm, Status status )
{
   const std::string nameStatus[] = { "SUCCESS", "TIMEOUT", "CONFLICT", "INFEASIBLE", "UNKNOWN" };
   return strm << nameStatus[status];
}

std::ostream &operator<<(std::ostream& strm, OptimisationResult const& result) {
    std::string layer_name = result.layer != nullptr ? result.layer->name : "NULL LAYER";

    return strm << "Optimisation Result: " << "Status=" << result.status << ". Final Layer=" << layer_name <<".";
}
