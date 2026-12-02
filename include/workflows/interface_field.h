#pragma once

#include <string>
#include "workflows/periodic_interface_patch.h"

namespace workflows {
// Save unscaled G0 template fields over one a1 period and the transverse window.
// grid_points sets the normal resolution; tangential spacing is no coarser.
// Stream one row at a time, independent of the global patch radius.
// Reconstruct a mode using source_speed * eigenvector coefficient.
void run_interface_field(const PeriodicInterfacePatch& p, int grid_points,
                         const std::string& prefix = "tessellated_interface");
}
