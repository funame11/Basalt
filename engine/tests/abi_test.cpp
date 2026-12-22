#include "basalt_abi.h"

#include <gtest/gtest.h>

TEST(Abi, LibraryReportsHeaderVersion) { EXPECT_EQ(basalt_abi_version(), BASALT_ABI_VERSION); }
